from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import redis.asyncio as aioredis
from celery import chain
from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from sqlalchemy import select, update
from sqlalchemy.orm import Session

from apps.api.schemas import EvalRunCreate,JobInitRequest, JobInitResponse, JobListItem, JobStatusResponse
from packages.core.config import get_settings
from packages.core.db import Base, engine, get_db
from packages.core.events import job_channel, publish_job_update
from packages.core.models import EvalRun, Job, JobStatus, SegmentReview, STTCache, Video
from packages.core.s3 import (
    ensure_bucket_exists,
    generate_download_url,
    generate_upload_url,
    head_object,
)
from workers.ai.tasks import run_agent_graph, transcribe_audio
from workers.media.tasks import extract_audio, render_video

settings = get_settings()
TERMINAL_STATES = {JobStatus.COMPLETED, JobStatus.FAILED}


@asynccontextmanager
async def lifespan(_: FastAPI):
    Base.metadata.create_all(bind=engine)
    ensure_bucket_exists()
    yield


app = FastAPI(title="AI Video Editor Pipeline API", version="1.0.0", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*", "X-Idempotency-Key", "X-Demo-Code"],
)


@app.get("/health")
def health():
    return {"status": "ok"}

def verify_demo_access(
    x_demo_code: str | None = Header(default=None, alias="X-Demo-Code"),
) -> None:
    expected = settings.demo_access_code.strip()
    if not expected:
        return
    if not x_demo_code or not hmac.compare_digest(x_demo_code.strip(), expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing demo access code.",
        )

@app.post("/api/v1/jobs/init", response_model=JobInitResponse, status_code=status.HTTP_201_CREATED)
def init_job(
    payload: JobInitRequest,
    db: Session = Depends(get_db),
    x_idempotency_key: str | None = Header(default=None),
):
    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if payload.file_size_bytes > max_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds the {settings.max_upload_size_mb} MB demo limit.",
        )

    idem_key = x_idempotency_key or payload.idempotency_key or str(uuid.uuid4())

    existing_job = db.scalar(select(Job).where(Job.idempotency_key == idem_key))
    if existing_job:
        video = db.get(Video, existing_job.video_id)
        upload_url = generate_upload_url(video.raw_s3_key, video.content_type)
        return JobInitResponse(
            job_id=existing_job.id,
            video_id=video.id,
            status=existing_job.status.value,
            upload_url=upload_url,
            s3_key=video.raw_s3_key,
            expires_in=settings.presign_expiry_seconds,
        )

    ext = Path(payload.filename).suffix.lower() or ".mp4"
    video_id = str(uuid.uuid4())
    raw_key = f"raw/{video_id}/input{ext}"

    video = Video(
        id=video_id,
        original_filename=payload.filename,
        content_type=payload.content_type,
        file_size_bytes=payload.file_size_bytes,
        raw_s3_key=raw_key,
    )
    job = Job(
        video_id=video_id,
        idempotency_key=idem_key,
        style_preset=payload.style_preset,
        status=JobStatus.PENDING_UPLOAD,
    )
    db.add(video)
    db.add(job)
    db.commit()
    db.refresh(job)

    upload_url = generate_upload_url(raw_key, payload.content_type)
    return JobInitResponse(
        job_id=job.id,
        video_id=video.id,
        status=job.status.value,
        upload_url=upload_url,
        s3_key=raw_key,
        expires_in=settings.presign_expiry_seconds,
    )


@app.post("/api/v1/jobs/{job_id}/start")
def start_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    video = db.get(Video, job.video_id)
    obj_meta = head_object(video.raw_s3_key)
    if not obj_meta:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file not found in object storage. Complete S3 PUT first.",
        )

    # Atomic state guard: prevents double-enqueueing if /start is called twice concurrently
    res = db.execute(
        update(Job)
        .where(Job.id == job_id, Job.status == JobStatus.PENDING_UPLOAD)
        .values(status=JobStatus.QUEUED, progress_pct=5, current_stage="queued")
    )
    db.commit()

    if res.rowcount == 0:
        return {"job_id": job_id, "status": job.status.value, "message": "Job already started"}

    publish_job_update(
        db,
        job_id,
        status=JobStatus.QUEUED,
        progress_pct=5,
        stage="queued",
        message="Upload verified. Pipeline queued.",
    )

    # Dispatch cross-queue pipeline: media_cpu -> ai_io -> ai_io -> media_cpu
    workflow = chain(
        extract_audio.s(job_id),
        transcribe_audio.s(),
        run_agent_graph.s(),
        render_video.s(),
    )
    workflow.apply_async()

    return {"job_id": job_id, "status": JobStatus.QUEUED.value, "message": "Pipeline started"}


@app.get("/api/v1/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    return JobStatusResponse(
        job_id=job.id,
        video_id=job.video_id,
        status=job.status.value,
        progress_pct=job.progress_pct,
        current_stage=job.current_stage,
        style_preset=job.style_preset,
        stage_metrics=job.stage_metrics,
        needs_human_review=job.needs_human_review,
        error_message=job.error_message,
        final_video_url=generate_download_url(job.final_s3_key) if job.final_s3_key else None,
        srt_url=generate_download_url(job.srt_s3_key) if job.srt_s3_key else None,
        ass_url=generate_download_url(job.ass_s3_key) if job.ass_s3_key else None,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )

@app.get("/api/v1/jobs/{job_id}/transcript")
def get_job_transcript(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")
    if not job.stt_cache_id:
        raise HTTPException(status_code=404, detail="Transcript not ready yet")

    cache = db.get(STTCache, job.stt_cache_id)
    full_text = " ".join(w["text"] for w in cache.raw_words)
    return {
        "job_id": job.id,
        "provider": cache.provider,
        "model_version": cache.model_version,
        "language": cache.language,
        "word_count": len(cache.raw_words),
        "cache_hit": bool(job.stage_metrics.get("stt_cache_hit", False)),
        "full_text": full_text,
        "words": cache.raw_words,
    }

@app.get("/api/v1/jobs/{job_id}/events")
async def stream_job_events(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    initial_snapshot = {
        "job_id": job.id,
        "status": job.status.value,
        "progress_pct": job.progress_pct,
        "stage": job.current_stage,
        "message": "Connected to live job stream.",
        "stage_metrics": job.stage_metrics,
        "error_message": job.error_message,
    }
    already_terminal = job.status in TERMINAL_STATES

    async def event_generator():
        yield f"data: {json.dumps(initial_snapshot)}\n\n"
        if already_terminal:
            return

        r = aioredis.from_url(settings.redis_pubsub_url, decode_responses=True)
        pubsub = r.pubsub()
        await pubsub.subscribe(job_channel(job_id))
        try:
            while True:
                msg = await pubsub.get_message(ignore_subscribe_messages=True, timeout=15.0)
                if msg is None:
                    yield ": keepalive\n\n"
                    continue
                data = msg["data"]
                yield f"data: {data}\n\n"
                parsed = json.loads(data)
                if parsed.get("status") in {s.value for s in TERMINAL_STATES}:
                    break
        except asyncio.CancelledError:
            pass
        finally:
            await pubsub.unsubscribe(job_channel(job_id))
            await pubsub.close()
            await r.aclose()

    return StreamingResponse(
    event_generator(),
    media_type="text/event-stream",
    headers={
        "Cache-Control": "no-cache, no-transform",
        "Connection": "keep-alive",
        "X-Accel-Buffering": "no",
    },
)

@app.get("/api/v1/jobs/{job_id}/reviews")
def get_job_reviews(job_id: str, db: Session = Depends(get_db)):
    job = db.get(Job, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found")

    reviews = db.scalars(
        select(SegmentReview)
        .where(SegmentReview.job_id == job_id)
        .order_by(SegmentReview.segment_index.asc(), SegmentReview.attempt_num.asc())
    ).all()

    return {
        "job_id": job.id,
        "status": job.status.value,
        "needs_human_review": job.needs_human_review,
        "edit_script": job.edit_script,
        "reviews": [
            {
                "segment_index": r.segment_index,
                "attempt_num": r.attempt_num,
                "raw_text": r.raw_text,
                "director_text": r.director_text,
                "edit_ops": r.edit_ops,
                "verifier_passed": r.verifier_passed,
                "verifier_issues": r.verifier_issues,
                "judge_score": r.judge_score,
                "judge_feedback": r.judge_feedback,
                "passed": r.passed,
            }
            for r in reviews
        ],
    }

@app.get("/api/v1/jobs", response_model=list[JobListItem])
def list_jobs(limit: int = 20, db: Session = Depends(get_db)):
    rows = db.execute(
        select(Job, Video)
        .join(Video, Job.video_id == Video.id)
        .order_by(Job.created_at.desc())
        .limit(min(limit, 50))
    ).all()

    items: list[JobListItem] = []
    for job, video in rows:
        metrics = job.stage_metrics or {}
        items.append(
            JobListItem(
                job_id=job.id,
                video_id=video.id,
                filename=video.original_filename,
                status=job.status.value,
                progress_pct=job.progress_pct,
                style_preset=job.style_preset,
                duration_sec=video.duration_sec,
                judge_avg_score=metrics.get("judge_avg_score"),
                total_cost_usd=metrics.get("total_cost_usd"),
                created_at=job.created_at,
            )
        )
    return items


@app.post("/api/v1/evals", status_code=status.HTTP_201_CREATED)
def create_eval_run(payload: EvalRunCreate, db: Session = Depends(get_db)):
    run = EvalRun(**payload.model_dump())
    db.add(run)
    db.commit()
    db.refresh(run)
    return {"id": run.id, "created_at": run.created_at}


@app.get("/api/v1/evals")
def list_eval_runs(limit: int = 20, db: Session = Depends(get_db)):
    runs = db.scalars(
        select(EvalRun).order_by(EvalRun.created_at.desc()).limit(min(limit, 50))
    ).all()
    return [
        {
            "id": r.id,
            "name": r.name,
            "stt_provider": r.stt_provider,
            "llm_fast_model": r.llm_fast_model,
            "llm_judge_model": r.llm_judge_model,
            "clip_count": r.clip_count,
            "baseline_wer": r.baseline_wer,
            "post_agent_wer": r.post_agent_wer,
            "wer_reduction_pct": r.wer_reduction_pct,
            "hallucination_rate": r.hallucination_rate,
            "judge_first_pass_rate": r.judge_first_pass_rate,
            "avg_judge_score": r.avg_judge_score,
            "clips_detail": r.clips_detail,
            "created_at": r.created_at,
        }
        for r in runs
    ]