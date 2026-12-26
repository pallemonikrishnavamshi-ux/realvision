"""Pydantic v2 API schemas for TRUEPIXEL."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AnalysisResultDTO(BaseModel):
    id: str
    task: str
    model_name: str
    model_version: str
    status: str
    prediction: Optional[str] = None
    confidence: Optional[float] = None
    threshold: Optional[float] = None
    inference_duration_ms: Optional[float] = None
    result_data: Optional[Dict[str, Any]] = None


class ForensicEvidenceDTO(BaseModel):
    id: str
    evidence_type: str
    label: str
    measurements: Optional[Dict[str, Any]] = None
    visualization_url: Optional[str] = None
    explanation: str


class VideoSegmentDTO(BaseModel):
    id: str
    start_time_s: float
    end_time_s: float
    category: str
    frame_count: int
    avg_ai_score: Optional[float] = None
    avg_deepfake_score: Optional[float] = None
    max_score: Optional[float] = None
    representative_frame_url: Optional[str] = None
    representative_heatmap_url: Optional[str] = None
    representative_timestamp_s: Optional[float] = None
    notes: Optional[str] = None


class AnalysisSummaryDTO(BaseModel):
    id: str
    title: str
    media_type: str
    original_filename: str
    file_size_bytes: int
    status: str
    progress: int
    progress_stage: Optional[str] = None
    summary_verdict: Optional[str] = None
    summary_confidence: Optional[float] = None
    thumbnail_url: Optional[str] = None
    parent_analysis_id: Optional[str] = None
    root_analysis_id: Optional[str] = None
    revision_number: int = 1
    revision_count: int = 1
    has_original_media: bool = False
    model_version_summary: Optional[str] = None
    created_at: datetime
    updated_at: datetime


class AnalysisDetailDTO(AnalysisSummaryDTO):
    media_url: Optional[str] = None
    media_mime_type: Optional[str] = None
    metadata_json: Optional[Dict[str, Any]] = None
    error_message: Optional[str] = None
    explanation_json: Optional[Dict[str, Any]] = None
    results: List[AnalysisResultDTO] = Field(default_factory=list)
    evidence_items: List[ForensicEvidenceDTO] = Field(default_factory=list)
    video_segments: List[VideoSegmentDTO] = Field(default_factory=list)
    has_report: bool = False


class RenameSessionRequest(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)


class TitleCheckResponse(BaseModel):
    available: bool
    normalized_title: str
    message: Optional[str] = None
    suggestions: List[str] = Field(default_factory=list)


class ReanalyzeResponseDTO(BaseModel):
    mode: str  # "sync" | "async"
    job_id: str
    analysis_id: str
    status: str
    progress: int
    stage: Optional[str] = None
    analysis: Optional[AnalysisDetailDTO] = None


class RevisionEntryDTO(BaseModel):
    id: str
    title: str
    parent_analysis_id: Optional[str] = None
    root_analysis_id: Optional[str] = None
    revision_number: int
    status: str
    summary_verdict: Optional[str] = None
    summary_confidence: Optional[float] = None
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    scores_by_task: Dict[str, Optional[float]] = Field(default_factory=dict)
    created_at: datetime


class RevisionsResponseDTO(BaseModel):
    root_analysis_id: str
    current_analysis_id: str
    revisions: List[RevisionEntryDTO] = Field(default_factory=list)
    comparison: Optional[Dict[str, Any]] = None


class JobStatusDTO(BaseModel):
    job_id: str
    analysis_id: str
    status: str
    progress: int
    stage: Optional[str] = None
    error_message: Optional[str] = None
    analysis: Optional[AnalysisDetailDTO] = None


class AnalysisListResponse(BaseModel):
    items: List[AnalysisSummaryDTO]
    total: int
