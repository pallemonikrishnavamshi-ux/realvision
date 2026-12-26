"""Relational database models for TRUEPIXEL."""

import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import DateTime, Float, ForeignKey, Index, Integer, JSON, String, Text, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.session import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return uuid.uuid4().hex


class AnalysisSession(Base):
    __tablename__ = "analysis_sessions"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    workspace_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    title: Mapped[str] = mapped_column(String(200), nullable=False)
    normalized_title: Mapped[Optional[str]] = mapped_column(String(220), nullable=True, index=True)
    media_type: Mapped[str] = mapped_column(String(16), nullable=False)  # "image" | "video" | "audio"
    original_filename: Mapped[str] = mapped_column(String(255), nullable=False)
    media_storage_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    media_mime_type: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    metadata_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    # Re-analysis revision lineage (preserves all previous versions)
    parent_analysis_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    root_analysis_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    revision_number: Mapped[int] = mapped_column(Integer, nullable=False, default=1)

    status: Mapped[str] = mapped_column(
        String(24), nullable=False, default="pending"
    )  # pending | processing | completed | failed
    progress: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    progress_stage: Mapped[Optional[str]] = mapped_column(String(120), nullable=True)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    summary_verdict: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    summary_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    explanation_json: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=_utcnow, onupdate=_utcnow, nullable=False
    )

    results: Mapped[List["AnalysisResult"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    evidence_items: Mapped[List["ForensicEvidence"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )
    video_segments: Mapped[List["VideoSegment"]] = relationship(
        back_populates="session", cascade="all, delete-orphan", order_by="VideoSegment.start_time_s"
    )
    reports: Mapped[List["ReportRecord"]] = relationship(
        back_populates="session", cascade="all, delete-orphan"
    )

    __table_args__ = (
        Index("ix_analysis_sessions_ws_created", "workspace_id", "created_at"),
        Index("ix_analysis_sessions_ws_media", "workspace_id", "media_type"),
        UniqueConstraint("workspace_id", "normalized_title", name="uq_analysis_ws_norm_title"),
    )


class AnalysisResult(Base):
    __tablename__ = "analysis_results"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    analysis_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("analysis_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    task: Mapped[str] = mapped_column(String(64), nullable=False)  # ai_generated | facial_deepfake
    model_name: Mapped[str] = mapped_column(String(200), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(32), nullable=False)  # completed | not_applicable | unavailable | failed
    prediction: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    threshold: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    inference_duration_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    result_data: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    session: Mapped["AnalysisSession"] = relationship(back_populates="results")


class ForensicEvidence(Base):
    __tablename__ = "forensic_evidence"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    analysis_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("analysis_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    evidence_type: Mapped[str] = mapped_column(String(64), nullable=False)
    label: Mapped[str] = mapped_column(String(160), nullable=False)
    measurements: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    visualization_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    explanation: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)

    session: Mapped["AnalysisSession"] = relationship(back_populates="evidence_items")


class VideoSegment(Base):
    __tablename__ = "video_segments"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    analysis_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("analysis_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    start_time_s: Mapped[float] = mapped_column(Float, nullable=False)
    end_time_s: Mapped[float] = mapped_column(Float, nullable=False)
    category: Mapped[str] = mapped_column(String(48), nullable=False)  # no_anomaly | ai_generated | facial_manipulation | inconclusive | not_analyzed
    frame_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    avg_ai_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    avg_deepfake_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    max_score: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    representative_frame_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    representative_heatmap_key: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    representative_timestamp_s: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    session: Mapped["AnalysisSession"] = relationship(back_populates="video_segments")


class ReportRecord(Base):
    __tablename__ = "reports"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, default=_uuid)
    analysis_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("analysis_sessions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    report_code: Mapped[str] = mapped_column(String(64), nullable=False, unique=True)
    generated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=_utcnow, nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)

    session: Mapped["AnalysisSession"] = relationship(back_populates="reports")
