from __future__ import annotations

import enum
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Enum,
    Float,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from packages.core.db import Base


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class JobStatus(str, enum.Enum):
    PENDING_UPLOAD = "PENDING_UPLOAD"
    QUEUED = "QUEUED"
    EXTRACTING = "EXTRACTING"
    TRANSCRIBING = "TRANSCRIBING"
    AGENT_EDITING = "AGENT_EDITING"
    RENDERING = "RENDERING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class Video(Base):
    __tablename__ = "videos"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    content_type: Mapped[str] = mapped_column(String(100), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False)

    raw_s3_key: Mapped[str] = mapped_column(String(512), nullable=False)
    audio_s3_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    audio_sha256: Mapped[str | None] = mapped_column(String(64), index=True, nullable=True)

    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    width: Mapped[int | None] = mapped_column(Integer, nullable=True)
    height: Mapped[int | None] = mapped_column(Integer, nullable=True)
    fps: Mapped[float | None] = mapped_column(Float, nullable=True)
    audio_chunks: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    jobs: Mapped[list[Job]] = relationship(back_populates="video")


class STTCache(Base):
    __tablename__ = "stt_cache"
    __table_args__ = (
        UniqueConstraint("audio_sha256", "provider", "model_version", name="uq_stt_cache_key"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    audio_sha256: Mapped[str] = mapped_column(String(64), index=True, nullable=False)
    provider: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    language: Mapped[str | None] = mapped_column(String(32), nullable=True)
    raw_words: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)


class Job(Base):
    __tablename__ = "jobs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    video_id: Mapped[str] = mapped_column(ForeignKey("videos.id"), index=True, nullable=False)
    idempotency_key: Mapped[str] = mapped_column(String(128), unique=True, nullable=False)

    status: Mapped[JobStatus] = mapped_column(
        Enum(JobStatus, name="job_status"),
        default=JobStatus.PENDING_UPLOAD,
        nullable=False,
        index=True,
    )
    progress_pct: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    current_stage: Mapped[str] = mapped_column(String(64), default="waiting_for_upload")
    style_preset: Mapped[str] = mapped_column(String(64), default="creator_bold")
    stt_cache_id: Mapped[str | None] = mapped_column(ForeignKey("stt_cache.id"), nullable=True)

    final_s3_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    ass_s3_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    srt_s3_key: Mapped[str | None] = mapped_column(String(512), nullable=True)
    edit_script: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)

    stage_metrics: Mapped[dict[str, Any]] = mapped_column(JSONB, default=dict, nullable=False)
    needs_human_review: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow
    )

    video: Mapped[Video] = relationship(back_populates="jobs")
    segment_reviews: Mapped[list[SegmentReview]] = relationship(back_populates="job")


class SegmentReview(Base):
    __tablename__ = "segment_reviews"
    __table_args__ = (
        Index("ix_segment_reviews_job_seg", "job_id", "segment_index"),
    )

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    job_id: Mapped[str] = mapped_column(ForeignKey("jobs.id"), nullable=False)
    segment_index: Mapped[int] = mapped_column(Integer, nullable=False)
    attempt_num: Mapped[int] = mapped_column(Integer, nullable=False)

    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    director_text: Mapped[str] = mapped_column(Text, nullable=False)
    edit_ops: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list, nullable=False)
    verifier_passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    verifier_issues: Mapped[list[str]] = mapped_column(JSONB, default=list, nullable=False)
    judge_score: Mapped[float] = mapped_column(Float, nullable=False)
    judge_feedback: Mapped[str] = mapped_column(Text, default="", nullable=False)
    passed: Mapped[bool] = mapped_column(Boolean, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)

    job: Mapped[Job] = relationship(back_populates="segment_reviews")

class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    stt_provider: Mapped[str] = mapped_column(String(64), nullable=False)
    llm_fast_model: Mapped[str] = mapped_column(String(64), nullable=False)
    llm_judge_model: Mapped[str] = mapped_column(String(64), nullable=False)

    clip_count: Mapped[int] = mapped_column(Integer, nullable=False)
    baseline_wer: Mapped[float] = mapped_column(Float, nullable=False)
    post_agent_wer: Mapped[float] = mapped_column(Float, nullable=False)
    wer_reduction_pct: Mapped[float] = mapped_column(Float, nullable=False)
    hallucination_rate: Mapped[float] = mapped_column(Float, nullable=False)
    judge_first_pass_rate: Mapped[float] = mapped_column(Float, nullable=False)
    avg_judge_score: Mapped[float] = mapped_column(Float, nullable=False)

    clips_detail: Mapped[list[dict[str, Any]]] = mapped_column(JSONB, default=list, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow)