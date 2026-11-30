from __future__ import annotations
import subprocess
from workers.media.subtitles import (
    build_kept_intervals,
    generate_ass,
    generate_srt,
    group_words_into_cues,
    remap_words_to_timeline,
)

import shutil
import time
from pathlib import Path

from packages.core.celery_app import celery_app
from packages.core.config import get_settings
from packages.core.db import SessionLocal
from packages.core.events import publish_job_update
from packages.core.models import Job, JobStatus, Video
from packages.core.s3 import get_internal_s3
from workers.media.ffmpeg_utils import (
    MediaExtractionError,
    detect_silence_midpoints,
    extract_16k_mono_wav,
    ffprobe_video,
    plan_chunks,
    sha256_file,
    slice_wav_chunks,
)

settings = get_settings()


@celery_app.task(name="workers.media.extract_audio", bind=True, max_retries=2)
def extract_audio(self, job_id: str) -> str:
    t0 = time.perf_counter()
    work_dir = Path("/tmp/jobs") / job_id / "extract"
    work_dir.mkdir(parents=True, exist_ok=True)
    s3 = get_internal_s3()

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        video = db.get(Video, job.video_id)

        publish_job_update(
            db,
            job_id,
            status=JobStatus.EXTRACTING,
            progress_pct=10,
            stage="extract_audio",
            message="Downloading video and extracting 16 kHz mono audio.",
        )

        try:
            raw_ext = Path(video.raw_s3_key).suffix or ".mp4"
            local_video = work_dir / f"input{raw_ext}"
            local_wav = work_dir / "audio.wav"

            s3.download_file(settings.s3_bucket, video.raw_s3_key, str(local_video))

            meta = ffprobe_video(local_video)
            if meta.duration_sec > 930.0:  # 15.5 min safety cap
                raise MediaExtractionError(
                    f"Video duration ({meta.duration_sec:.1f}s) exceeds 15-minute limit."
                )

            extract_16k_mono_wav(local_video, local_wav)
            audio_hash = sha256_file(local_wav)

            audio_s3_key = f"audio/{video.id}/audio_16k.wav"
            s3.upload_file(
                str(local_wav),
                settings.s3_bucket,
                audio_s3_key,
                ExtraArgs={"ContentType": "audio/wav"},
            )

            publish_job_update(
                db,
                job_id,
                progress_pct=18,
                stage="chunking_audio",
                message="Detecting silence boundaries and slicing audio chunks.",
            )

            silences = detect_silence_midpoints(local_wav)
            windows = plan_chunks(
                duration_sec=meta.duration_sec,
                silence_midpoints=silences,
                target_sec=settings.stt_chunk_target_sec,
                max_sec=settings.stt_chunk_max_sec,
            )
            chunk_specs = slice_wav_chunks(local_wav, work_dir / "chunks", windows)

            chunk_manifest: list[dict] = []
            for spec in chunk_specs:
                chunk_key = f"audio/{video.id}/chunks/chunk_{spec.index:04d}.wav"
                s3.upload_file(
                    str(spec.local_path),
                    settings.s3_bucket,
                    chunk_key,
                    ExtraArgs={"ContentType": "audio/wav"},
                )
                chunk_manifest.append(
                    {
                        "index": spec.index,
                        "s3_key": chunk_key,
                        "start_sec": spec.start_sec,
                        "end_sec": spec.end_sec,
                        "duration_sec": round(spec.end_sec - spec.start_sec, 3),
                    }
                )

            video.duration_sec = meta.duration_sec
            video.width = meta.width
            video.height = meta.height
            video.fps = meta.fps
            video.audio_s3_key = audio_s3_key
            video.audio_sha256 = audio_hash
            video.audio_chunks = chunk_manifest
            db.commit()

            elapsed = round(time.perf_counter() - t0, 2)
            publish_job_update(
                db,
                job_id,
                progress_pct=25,
                stage="audio_ready",
                message=f"Extracted {meta.duration_sec:.1f}s audio into {len(chunk_manifest)} silence-aligned chunk(s).",
                metrics_delta={
                    "extract_sec": elapsed,
                    "duration_sec": meta.duration_sec,
                    "chunk_count": len(chunk_manifest),
                    "audio_sha256": audio_hash,
                },
            )
            return job_id

        except MediaExtractionError as exc:
            publish_job_update(
                db,
                job_id,
                status=JobStatus.FAILED,
                stage="extract_audio_failed",
                message="Audio extraction failed.",
                error_message=str(exc),
            )
            raise
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)


@celery_app.task(name="workers.media.render_video", bind=True, max_retries=2)
def render_video(self, job_id: str) -> str:
    t0 = time.perf_counter()
    work_dir = Path("/tmp/jobs") / job_id / "render"
    work_dir.mkdir(parents=True, exist_ok=True)
    s3 = get_internal_s3()

    with SessionLocal() as db:
        job = db.get(Job, job_id)
        if not job:
            raise ValueError(f"Job {job_id} not found")
        video = db.get(Video, job.video_id)

        publish_job_update(
            db,
            job_id,
            status=JobStatus.RENDERING,
            progress_pct=82,
            stage="compiling_subtitles",
            message="Compiling remapped timeline, SRT, and styled ASS subtitles.",
        )

        try:
            raw_ext = Path(video.raw_s3_key).suffix or ".mp4"
            local_input = work_dir / f"input{raw_ext}"
            local_output = work_dir / "final.mp4"
            local_srt = work_dir / "subtitles.srt"
            local_ass = work_dir / "subtitles.ass"

            s3.download_file(settings.s3_bucket, video.raw_s3_key, str(local_input))

            edit_script = job.edit_script or {}
            cleaned_words = edit_script.get("cleaned_words", [])
            highlight_ids = set(edit_script.get("highlight_word_ids", []))
            cut_ranges = edit_script.get("cut_ranges", [])

            duration = float(video.duration_sec or 0.0)
            width = int(video.width or 1920)
            height = int(video.height or 1080)

            kept_intervals = build_kept_intervals(duration, cut_ranges)
            has_cuts = not (
                len(kept_intervals) == 1
                and kept_intervals[0][0] <= 0.05
                and abs(kept_intervals[0][1] - duration) <= 0.1
            )

            remapped_words = remap_words_to_timeline(cleaned_words, kept_intervals)
            cues = group_words_into_cues(remapped_words)

            srt_content = generate_srt(cues)
            ass_content = generate_ass(
                cues=cues,
                width=width,
                height=height,
                highlight_word_ids=highlight_ids,
                style_preset=job.style_preset,
            )

            local_srt.write_text(srt_content, encoding="utf-8")
            local_ass.write_text(ass_content, encoding="utf-8")

            publish_job_update(
                db,
                job_id,
                status=JobStatus.RENDERING,
                progress_pct=88,
                stage="rendering_video",
                message=(
                    f"Burning {len(cues)} styled subtitle cue(s)"
                    + (f" across {len(kept_intervals)} kept cut segment(s)" if has_cuts else "")
                    + " via single-pass FFmpeg."
                ),
            )

            if has_cuts:
                # Single-pass trim + concat + ASS burn-in (zero generational re-encode loss)
                filter_lines: list[str] = []
                concat_inputs: list[str] = []
                for i, (s, e) in enumerate(kept_intervals):
                    filter_lines.append(f"[0:v]trim=start={s:.3f}:end={e:.3f},setpts=PTS-STARTPTS[v{i}];")
                    filter_lines.append(f"[0:a]atrim=start={s:.3f}:end={e:.3f},asetpts=PTS-STARTPTS[a{i}];")
                    concat_inputs.append(f"[v{i}][a{i}]")
                concat_str = "".join(concat_inputs)
                filter_lines.append(
                    f"{concat_str}concat=n={len(kept_intervals)}:v=1:a=1[vcat][acat];"
                )
                if cues:
                    filter_lines.append("[vcat]ass=subtitles.ass[vout]")
                    v_map = "[vout]"
                else:
                    v_map = "[vcat]"

                filter_script = work_dir / "filtergraph.txt"
                filter_script.write_text("\n".join(filter_lines), encoding="utf-8")

                cmd = [
                    "ffmpeg", "-y",
                    "-i", local_input.name,
                    "-filter_complex_script", filter_script.name,
                    "-map", v_map,
                    "-map", "[acat]",
                    "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart",
                    local_output.name,
                ]
            else:
                cmd = ["ffmpeg", "-y", "-i", local_input.name]
                if cues:
                    cmd.extend(["-vf", "ass=subtitles.ass"])
                cmd.extend([
                    "-c:v", "libx264", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-b:a", "128k",
                    "-movflags", "+faststart",
                    local_output.name,
                ])

            proc = subprocess.run(
                cmd,
                cwd=str(work_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"FFmpeg render failed: {proc.stderr[-600:]}")

            final_s3_key = f"outputs/{job_id}/final.mp4"
            srt_s3_key = f"outputs/{job_id}/subtitles.srt"
            ass_s3_key = f"outputs/{job_id}/subtitles.ass"

            s3.upload_file(str(local_output), settings.s3_bucket, final_s3_key, ExtraArgs={"ContentType": "video/mp4"})
            s3.upload_file(str(local_srt), settings.s3_bucket, srt_s3_key, ExtraArgs={"ContentType": "text/plain; charset=utf-8"})
            s3.upload_file(str(local_ass), settings.s3_bucket, ass_s3_key, ExtraArgs={"ContentType": "text/plain; charset=utf-8"})

            # Persist remapped words back into edit_script so the web player click-to-seek matches final.mp4
            updated_script = dict(edit_script)
            updated_script["remapped_words"] = remapped_words
            updated_script["kept_intervals"] = kept_intervals
            updated_script["cue_count"] = len(cues)

            job.final_s3_key = final_s3_key
            job.srt_s3_key = srt_s3_key
            job.ass_s3_key = ass_s3_key
            job.edit_script = updated_script
            db.commit()

            elapsed = round(time.perf_counter() - t0, 2)
            stt_cost = float((job.stage_metrics or {}).get("stt_cost_usd", 0.0))
            llm_cost = float((job.stage_metrics or {}).get("llm_cost_usd", 0.0))
            total_cost = round(stt_cost + llm_cost, 6)
            cost_per_min = round(total_cost / max(duration / 60.0, 0.01), 6)

            publish_job_update(
                db,
                job_id,
                status=JobStatus.COMPLETED,
                progress_pct=100,
                stage="completed",
                message=f"Final subtitled video rendered ({len(cues)} cues in {elapsed}s).",
                metrics_delta={
                    "render_sec": elapsed,
                    "subtitle_cues": len(cues),
                    "cuts_applied": has_cuts,
                    "total_cost_usd": total_cost,
                    "cost_per_video_min_usd": cost_per_min,
                },
            )
            return job_id

        except Exception as exc:
            publish_job_update(
                db,
                job_id,
                status=JobStatus.FAILED,
                stage="render_failed",
                message="Video rendering failed.",
                error_message=str(exc),
            )
            raise
        finally:
            shutil.rmtree(work_dir, ignore_errors=True)