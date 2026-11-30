from __future__ import annotations
from langgraph.checkpoint.postgres import PostgresSaver
from workers.ai.agents.graph import (
    apply_edit_ops,
    build_segment_graph,
    partition_words_into_segments,
)

import time
from typing import Any

from celery import chord
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert as pg_insert

from packages.core.celery_app import celery_app
from packages.core.config import get_settings
from packages.core.db import SessionLocal
from packages.core.events import publish_job_update
from packages.core.models import Job, JobStatus, STTCache, Video
from packages.core.s3 import get_internal_s3
from workers.ai.stt.base import STTProviderError
from workers.ai.stt.factory import get_provider_cache_identity, get_stt_provider

settings = get_settings()


@celery_app.task(name="workers.ai.transcribe_audio", bind=True)
def transcribe_audio(self, job_id: str) -> str:
    """
    Coordinator task:
    1. Checks PostgreSQL stt_cache by (audio_sha256, provider, model_version).
    2. On cache HIT: attaches cache ID and advances immediately ($0 STT cost).
    3. On cache MISS: replaces itself with a parallel Celery chord over all chunks.
    """
    with SessionLocal() as db:
        job = db.get(Job, job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        video = db.get(Video, job.video_id)

        primary_name = settings.stt_provider.lower()
        provider_key, model_ver = get_provider_cache_identity(primary_name)

        cached = db.scalar(
            select(STTCache).where(
                STTCache.audio_sha256 == video.audio_sha256,
                STTCache.provider == provider_key,
                STTCache.model_version == model_ver,
            )
        )

        if cached:
            job.stt_cache_id = cached.id
            db.commit()
            publish_job_update(
                db,
                job_id,
                status=JobStatus.TRANSCRIBING,
                progress_pct=50,
                stage="stt_cache_hit",
                message=f"STT cache hit ({provider_key}/{model_ver}). Skipped transcription ({len(cached.raw_words)} words).",
                metrics_delta={
                    "stt_cache_hit": True,
                    "stt_provider": cached.provider,
                    "stt_model": cached.model_version,
                    "stt_word_count": len(cached.raw_words),
                    "stt_cost_usd": 0.0,
                    "stt_sec": 0.0,
                },
            )
            return job_id

        chunks = video.audio_chunks or []
        if not chunks:
            publish_job_update(
                db,
                job_id,
                status=JobStatus.FAILED,
                stage="stt_failed",
                message="No audio chunks found to transcribe.",
                error_message="Video audio_chunks manifest is empty.",
            )
            raise ValueError("Video audio_chunks manifest is empty.")

        publish_job_update(
            db,
            job_id,
            status=JobStatus.TRANSCRIBING,
            progress_pct=30,
            stage="transcribing_chunks",
            message=f"Dispatching {len(chunks)} audio chunk(s) in parallel to {primary_name}.",
        )

    started_at = time.perf_counter()
    header = [
        transcribe_chunk.s(
            job_id=job_id,
            chunk_meta=c,
            primary_provider=primary_name,
            fallback_provider=settings.stt_fallback_provider.lower(),
        )
        for c in chunks
    ]
    callback = merge_transcript_chunks.s(
        job_id=job_id,
        started_at=started_at,
    )
    # Splice the map-reduce chord directly into the running outer chain without blocking
    raise self.replace(chord(header, callback))


@celery_app.task(name="workers.ai.transcribe_chunk", bind=True, max_retries=2)
def transcribe_chunk(
    self,
    job_id: str,
    chunk_meta: dict[str, Any],
    primary_provider: str,
    fallback_provider: str,
) -> dict[str, Any]:
    s3 = get_internal_s3()
    obj = s3.get_object(Bucket=settings.s3_bucket, Key=chunk_meta["s3_key"])
    audio_bytes = obj["Body"].read()
    duration_sec = float(chunk_meta["duration_sec"])

    used_fallback = False
    try:
        provider = get_stt_provider(primary_provider)
        result = provider.transcribe_wav_bytes(audio_bytes, duration_sec)
    except STTProviderError as primary_err:
        # Retry transient errors once before falling back to secondary provider
        if primary_err.retryable and self.request.retries < 1:
            raise self.retry(exc=primary_err, countdown=2 * (self.request.retries + 1))

        if fallback_provider and fallback_provider != primary_provider:
            try:
                fb = get_stt_provider(fallback_provider)
                result = fb.transcribe_wav_bytes(audio_bytes, duration_sec)
                used_fallback = True
            except STTProviderError as fb_err:
                raise STTProviderError(
                    f"Primary ({primary_provider}) failed: {primary_err} | "
                    f"Fallback ({fallback_provider}) failed: {fb_err}",
                    retryable=False,
                ) from fb_err
        else:
            raise

    return {
        "index": int(chunk_meta["index"]),
        "start_offset_sec": float(chunk_meta["start_sec"]),
        "provider": result.provider,
        "model_version": result.model_version,
        "language": result.language,
        "used_fallback": used_fallback,
        "estimated_cost_usd": result.estimated_cost_usd,
        "words": [
            {
                "text": w.text,
                "start": w.start,
                "end": w.end,
                "confidence": w.confidence,
                "speaker": w.speaker,
            }
            for w in result.words
        ],
    }


@celery_app.task(name="workers.ai.merge_transcript_chunks", bind=True)
def merge_transcript_chunks(
    self,
    chunk_results: list[dict[str, Any]],
    job_id: str,
    started_at: float,
) -> str:
    """Reduce step: sort chunks, shift timestamps by chunk offset, assign monotonic word_ids, persist STTCache."""
    ordered = sorted(chunk_results, key=lambda c: c["index"])

    merged_words: list[dict[str, Any]] = []
    word_counter = 1
    total_cost = 0.0
    providers_used: set[str] = set()
    models_used: set[str] = set()
    languages_seen: list[str] = []
    fallback_chunks = 0

    for chunk in ordered:
        offset = float(chunk["start_offset_sec"])
        total_cost += float(chunk.get("estimated_cost_usd", 0.0))
        providers_used.add(chunk["provider"])
        models_used.add(chunk["model_version"])
        if chunk.get("language"):
            languages_seen.append(chunk["language"])
        if chunk.get("used_fallback"):
            fallback_chunks += 1

        for w in chunk["words"]:
            merged_words.append(
                {
                    "id": f"w_{word_counter:05d}",
                    "text": w["text"],
                    "start": round(float(w["start"]) + offset, 3),
                    "end": round(float(w["end"]) + offset, 3),
                    "confidence": float(w.get("confidence", 1.0)),
                    "speaker": w.get("speaker"),
                }
            )
            word_counter += 1

    resolved_provider = "+".join(sorted(providers_used)) or settings.stt_provider
    resolved_model = "+".join(sorted(models_used)) or "unknown"
    primary_lang = max(set(languages_seen), key=languages_seen.count) if languages_seen else "multi"

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        video = db.get(Video, job.video_id)

        # Idempotent upsert into stt_cache (safe under concurrent duplicate uploads)
        stmt = (
            pg_insert(STTCache)
            .values(
                audio_sha256=video.audio_sha256,
                provider=resolved_provider,
                model_version=resolved_model,
                language=primary_lang,
                raw_words=merged_words,
            )
            .on_conflict_do_nothing(
                index_elements=["audio_sha256", "provider", "model_version"]
            )
        )
        db.execute(stmt)
        db.commit()

        cache_row = db.scalar(
            select(STTCache).where(
                STTCache.audio_sha256 == video.audio_sha256,
                STTCache.provider == resolved_provider,
                STTCache.model_version == resolved_model,
            )
        )
        job.stt_cache_id = cache_row.id
        db.commit()

        elapsed = round(time.perf_counter() - started_at, 2)
        publish_job_update(
            db,
            job_id,
            status=JobStatus.TRANSCRIBING,
            progress_pct=50,
            stage="transcription_complete",
            message=(
                f"Transcribed {len(merged_words)} words across {len(ordered)} chunk(s) "
                f"via {resolved_provider}"
                + (f" ({fallback_chunks} fallback)" if fallback_chunks else "")
                + "."
            ),
            metrics_delta={
                "stt_cache_hit": False,
                "stt_provider": resolved_provider,
                "stt_model": resolved_model,
                "stt_language": primary_lang,
                "stt_word_count": len(merged_words),
                "stt_fallback_chunks": fallback_chunks,
                "stt_cost_usd": round(total_cost, 6),
                "stt_sec": elapsed,
            },
        )

    return job_id


@celery_app.task(name="workers.ai.run_agent_graph", bind=True, max_retries=2)
def run_agent_graph(self, job_id: str) -> str:
    t0 = time.perf_counter()

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        if not job.stt_cache_id:
            raise ValueError(f"Job {job_id} has no stt_cache_id")

        cache = db.get(STTCache, job.stt_cache_id)
        raw_words = list(cache.raw_words or [])

        if not raw_words:
            job.edit_script = {
                "raw_text": "",
                "cleaned_text": "",
                "cleaned_words": [],
                "highlight_word_ids": [],
                "cut_ranges": [],
                "segments_summary": [],
            }
            db.commit()
            publish_job_update(
                db,
                job_id,
                status=JobStatus.AGENT_EDITING,
                progress_pct=78,
                stage="agent_editing_complete",
                message="No spoken words detected; skipping agent edits.",
            )
            return job_id

        segments = partition_words_into_segments(raw_words)
        publish_job_update(
            db,
            job_id,
            status=JobStatus.AGENT_EDITING,
            progress_pct=52,
            stage="agent_editing",
            message=f"Starting Director -> Verifier -> Judge loop across {len(segments)} segment(s).",
        )

    cleaned_words_all: list[dict[str, Any]] = []
    highlights_all: list[str] = []
    cuts_all: list[dict[str, Any]] = []
    segments_summary: list[dict[str, Any]] = []

    total_in_tokens = 0
    total_out_tokens = 0
    total_llm_cost = 0.0
    first_pass_count = 0
    total_retries = 0
    scores: list[float] = []
    any_human_review = False
    prev_context = ""

    try:
        with PostgresSaver.from_conn_string(settings.langgraph_db_uri) as checkpointer:
            checkpointer.setup()
            graph = build_segment_graph(checkpointer)

            for idx, seg_words in enumerate(segments):
                init_state = {
                    "job_id": job_id,
                    "segment_index": idx,
                    "prev_context": prev_context,
                    "raw_words": seg_words,
                    "edit_ops": [],
                    "highlight_word_ids": [],
                    "cut_ranges": [],
                    "proposed_text": "",
                    "verifier_passed": False,
                    "verifier_issues": [],
                    "judge_score": 0.0,
                    "judge_feedback": "",
                    "attempt": 0,
                    "max_attempts": settings.agent_max_retries,
                    "needs_human_review": False,
                    "best_score": -1.0,
                    "best_verifier_passed": False,
                    "best_edit_ops": [],
                    "best_highlight_word_ids": [],
                    "best_cut_ranges": [],
                    "best_text": "",
                    "input_tokens": 0,
                    "output_tokens": 0,
                    "token_cost_usd": 0.0,
                }

                config = {"configurable": {"thread_id": f"{job_id}:seg:{idx}"}}
                final_state = graph.invoke(init_state, config=config)

                seg_cleaned, seg_text = apply_edit_ops(seg_words, final_state["edit_ops"])
                cleaned_words_all.extend(seg_cleaned)
                highlights_all.extend(final_state["highlight_word_ids"])
                cuts_all.extend(final_state["cut_ranges"])

                attempts_used = int(final_state["attempt"])
                if attempts_used == 1 and not final_state["needs_human_review"]:
                    first_pass_count += 1
                total_retries += max(0, attempts_used - 1)
                scores.append(float(final_state["judge_score"]))
                total_in_tokens += int(final_state["input_tokens"])
                total_out_tokens += int(final_state["output_tokens"])
                total_llm_cost += float(final_state["token_cost_usd"])
                if final_state["needs_human_review"]:
                    any_human_review = True

                # Pass last ~20 words as continuity context for the next segment
                prev_context = " ".join(seg_text.split()[-20:])

                segments_summary.append(
                    {
                        "segment_index": idx,
                        "attempts": attempts_used,
                        "judge_score": final_state["judge_score"],
                        "verifier_passed": final_state["verifier_passed"],
                        "needs_human_review": final_state["needs_human_review"],
                        "edits_count": len(final_state["edit_ops"]),
                    }
                )

                pct = 52 + int(((idx + 1) / len(segments)) * 26)  # 52% -> 78%
                with SessionLocal() as db:
                    publish_job_update(
                        db,
                        job_id,
                        status=JobStatus.AGENT_EDITING,
                        progress_pct=pct,
                        stage=f"agent_segment_{idx + 1}_of_{len(segments)}",
                        message=(
                            f"Segment {idx + 1}/{len(segments)} reviewed "
                            f"(score={final_state['judge_score']:.1f}/5, attempts={attempts_used})."
                        ),
                    )
    except Exception as exc:
        with SessionLocal() as db:
            publish_job_update(
                db,
                job_id,
                status=JobStatus.FAILED,
                stage="agent_editing_failed",
                message="Multi-agent editing failed.",
                error_message=str(exc),
            )
        raise

    raw_full_text = " ".join(w["text"] for w in raw_words)
    cleaned_full_text = " ".join(w["text"] for w in cleaned_words_all)
    avg_score = round(sum(scores) / len(scores), 2) if scores else 0.0
    first_pass_rate = round((first_pass_count / len(segments)) * 100.0, 1) if segments else 100.0
    elapsed = round(time.perf_counter() - t0, 2)

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        job.edit_script = {
            "raw_text": raw_full_text,
            "cleaned_text": cleaned_full_text,
            "cleaned_words": cleaned_words_all,
            "highlight_word_ids": highlights_all,
            "cut_ranges": cuts_all,
            "segments_summary": segments_summary,
        }
        job.needs_human_review = any_human_review
        db.commit()

        publish_job_update(
            db,
            job_id,
            status=JobStatus.AGENT_EDITING,
            progress_pct=78,
            stage="agent_editing_complete",
            message=(
                f"Agent review complete: avg judge score {avg_score}/5.0, "
                f"first-pass rate {first_pass_rate}%."
            ),
            metrics_delta={
                "agent_sec": elapsed,
                "llm_provider": settings.llm_provider,
                "llm_fast_model": settings.llm_fast_model,
                "llm_judge_model": settings.llm_judge_model,
                "llm_input_tokens": total_in_tokens,
                "llm_output_tokens": total_out_tokens,
                "llm_cost_usd": round(total_llm_cost, 6),
                "judge_avg_score": avg_score,
                "judge_first_pass_rate_pct": first_pass_rate,
                "judge_retry_count": total_retries,
                "segment_count": len(segments),
            },
        )

    return job_id