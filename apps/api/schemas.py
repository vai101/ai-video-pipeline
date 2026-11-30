from __future__ import annotations

from datetime import datetime
from typing import Any
from pydantic import BaseModel, Field, field_validator

ALLOWED_CONTENT_TYPES = {"video/mp4", "video/quicktime", "video/webm"}


class JobInitRequest(BaseModel):
    filename: str = Field(min_length=1, max_length=255)
    content_type: str
    file_size_bytes: int = Field(gt=0)
    style_preset: str = Field(default="creator_bold")
    idempotency_key: str | None = Field(default=None, max_length=128)

    @field_validator("content_type")
    @classmethod
    def validate_content_type(cls, v: str) -> str:
        if v not in ALLOWED_CONTENT_TYPES:
            raise ValueError(f"Unsupported content_type. Allowed: {sorted(ALLOWED_CONTENT_TYPES)}")
        return v


class JobInitResponse(BaseModel):
    job_id: str
    video_id: str
    status: str
    upload_url: str
    s3_key: str
    expires_in: int


class JobStatusResponse(BaseModel):
    job_id: str
    video_id: str
    status: str
    progress_pct: int
    current_stage: str
    style_preset: str
    stage_metrics: dict[str, Any]
    needs_human_review: bool
    error_message: str | None = None
    final_video_url: str | None = None
    srt_url: str | None = None
    ass_url: str | None = None
    created_at: datetime
    updated_at: datetime


class JobListItem(BaseModel):
    job_id: str
    video_id: str
    filename: str
    status: str
    progress_pct: int
    style_preset: str
    duration_sec: float | None = None
    judge_avg_score: float | None = None
    total_cost_usd: float | None = None
    created_at: datetime


class EvalRunCreate(BaseModel):
    name: str
    stt_provider: str
    llm_fast_model: str
    llm_judge_model: str
    clip_count: int
    baseline_wer: float
    post_agent_wer: float
    wer_reduction_pct: float
    hallucination_rate: float
    judge_first_pass_rate: float
    avg_judge_score: float
    clips_detail: list[dict[str, Any]]