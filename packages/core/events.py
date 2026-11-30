from __future__ import annotations

import json
from typing import Any

import redis
from sqlalchemy.orm import Session

from packages.core.config import get_settings
from packages.core.models import Job, JobStatus

settings = get_settings()
_sync_redis = redis.Redis.from_url(settings.redis_pubsub_url, decode_responses=True)


def job_channel(job_id: str) -> str:
    return f"job:{job_id}:events"


def publish_job_update(
    db: Session,
    job_id: str,
    *,
    status: JobStatus | None = None,
    progress_pct: int | None = None,
    stage: str | None = None,
    message: str = "",
    metrics_delta: dict[str, Any] | None = None,
    error_message: str | None = None,
) -> dict[str, Any]:
    job = db.get(Job, job_id)
    if not job:
        raise ValueError(f"Job {job_id} not found")

    if status is not None:
        job.status = status
    if progress_pct is not None:
        job.progress_pct = progress_pct
    if stage is not None:
        job.current_stage = stage
    if error_message is not None:
        job.error_message = error_message
    if metrics_delta:
        merged = dict(job.stage_metrics or {})
        merged.update(metrics_delta)
        job.stage_metrics = merged

    db.commit()
    db.refresh(job)

    payload = {
        "job_id": job.id,
        "status": job.status.value,
        "progress_pct": job.progress_pct,
        "stage": job.current_stage,
        "message": message,
        "stage_metrics": job.stage_metrics,
        "error_message": job.error_message,
    }
    _sync_redis.publish(job_channel(job_id), json.dumps(payload))
    return payload