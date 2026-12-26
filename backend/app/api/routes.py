"""FastAPI routes for TRUEPIXEL."""

import json
import logging
import mimetypes
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import (
    APIRouter,
    Depends,
    File,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    status,
)
from fastapi.responses import FileResponse, StreamingResponse
from sqlalchemy import desc, or_
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import (
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    get_or_create_workspace_id,
    require_workspace_id,
    verify_image_signature,
    verify_video_signature,
)
from app.database.models import AnalysisSession, ForensicEvidence, ReportRecord, VideoSegment
from app.database.session import get_db
from app.ml.registry import model_registry
from app.reports.pdf_generator import generate_forensic_pdf
from app.schemas.analysis import (
    AnalysisDetailDTO,
    AnalysisListResponse,
    JobStatusDTO,
    RenameSessionRequest,
)
from app.services.analysis_service import (
    enqueue_video_analysis,
    run_image_analysis,
    to_detail_dto,
    to_summary_dto,
)
from app.services.storage import storage_service

logger = logging.getLogger(__name__)
router = APIRouter()


@router.get("/health", tags=["Health"])
def health_check() -> Dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "service": settings.app_name,
        "version": settings.app_version,
        "environment": settings.environment,
        "limits": {
            "max_image_size_mb": settings.max_image_size_mb,
            "max_video_size_mb": settings.max_video_size_mb,
            "max_video_duration_seconds": settings.max_video_duration_seconds,
            "video_sample_fps": settings.video_sample_fps,
            "max_concurrent_video_jobs": settings.max_concurrent_video_jobs,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/health/models", tags=["Health"])
def health_models() -> Dict[str, Any]:
    return model_registry.get_health_status()


@router.get("/api/models", tags=["Models"])
def list_models() -> Dict[str, Any]:
    return {"models": model_registry.get_models_info()}


@router.get("/api/models/performance", tags=["Models"])
def get_model_performance() -> Dict[str, Any]:
    """
    Returns genuine evaluation metrics loaded strictly from saved JSON artifacts
    in `evaluation/metrics/`. Never fabricates scores.
    """
    settings = get_settings()
    metrics_dir = Path(settings.eval_metrics_dir)
    models_info = model_registry.get_models_info()

    artifact_path = metrics_dir / "latest_evaluation.json"
    if artifact_path.exists():
        try:
            data = json.loads(artifact_path.read_text(encoding="utf-8"))
            data["live_models"] = models_info
            return data
        except Exception as exc:
            logger.warning("Failed to read evaluation artifact: %s", exc)

    return {
        "evaluated": False,
        "generated_at": None,
        "dataset": None,
        "models": [],
        "live_models": models_info,
        "notes": (
            "No held-out evaluation artifact found yet. Run `python evaluation/scripts/evaluate_models.py` "
            "to generate genuine accuracy, precision, recall, F1, ROC-AUC, and confusion matrix measurements."
        ),
    }


@router.post("/api/workspace/init", tags=["Workspace"])
def init_workspace(request: Request, response: Response) -> Dict[str, Any]:
    ws_id, created = get_or_create_workspace_id(request, response)
    return {"workspace_initialized": True, "created": created, "workspace_prefix": ws_id[:8]}


@router.post(
    "/api/analysis/image",
    response_model=AnalysisDetailDTO,
    status_code=status.HTTP_201_CREATED,
    tags=["Analysis"],
)
async def analyze_image(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    ws_id, _ = get_or_create_workspace_id(request, response)

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_IMAGE_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported image format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_IMAGE_EXTENSIONS))}.",
        )

    raw = await file.read(settings.max_image_bytes + 1)
    if len(raw) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded file is empty.")
    if len(raw) > settings.max_image_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Image exceeds maximum size of {settings.max_image_size_mb} MB.",
        )

    if verify_image_signature(raw) is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File content does not match a valid image signature (JPEG, PNG, WebP, or BMP).",
        )

    try:
        session = run_image_analysis(
            db=db,
            workspace_id=ws_id,
            original_filename=file.filename or "image.png",
            content_type=file.content_type or "image/png",
            raw_bytes=raw,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if session.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=session.error_message or "Image inference failed.",
        )
    return to_detail_dto(session)


@router.post(
    "/api/analysis/video",
    response_model=JobStatusDTO,
    status_code=status.HTTP_202_ACCEPTED,
    tags=["Analysis"],
)
async def analyze_video(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    ws_id, _ = get_or_create_workspace_id(request, response)

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported video format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))}.",
        )

    raw = await file.read(settings.max_video_bytes + 1)
    if len(raw) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded video file is empty.")
    if len(raw) > settings.max_video_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Video exceeds maximum size of {settings.max_video_size_mb} MB.",
        )

    if verify_video_signature(raw) is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File content does not match a valid video signature (MP4, MOV, AVI, MKV, or WebM).",
        )

    try:
        session = enqueue_video_analysis(
            db=db,
            workspace_id=ws_id,
            original_filename=file.filename or "video.mp4",
            content_type=file.content_type or "video/mp4",
            raw_bytes=raw,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return JobStatusDTO(
        job_id=session.id,
        analysis_id=session.id,
        status=session.status,
        progress=session.progress,
        stage=session.progress_stage,
        error_message=session.error_message,
        analysis=to_detail_dto(session),
    )


@router.get("/api/jobs/{job_id}", response_model=JobStatusDTO, tags=["Analysis"])
def get_job_status(
    job_id: str,
    request: Request,
    db: Session = Depends(get_db),
):
    ws_id = require_workspace_id(request)
    if not ws_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    session = (
        db.query(AnalysisSession)
        .filter(AnalysisSession.id == job_id, AnalysisSession.workspace_id == ws_id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Job not found.")
    return JobStatusDTO(
        job_id=session.id,
        analysis_id=session.id,
        status=session.status,
        progress=session.progress,
        stage=session.progress_stage,
        error_message=session.error_message,
        analysis=to_detail_dto(session) if session.status in ("completed", "failed") else None,
    )


@router.get("/api/analyses", response_model=AnalysisListResponse, tags=["History"])
def list_analyses(
    request: Request,
    response: Response,
    q: Optional[str] = Query(default=None, max_length=120),
    media_type: Optional[str] = Query(default=None, pattern="^(image|video)$"),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
):
    ws_id, _ = get_or_create_workspace_id(request, response)
    query = db.query(AnalysisSession).filter(AnalysisSession.workspace_id == ws_id)
    if media_type:
        query = query.filter(AnalysisSession.media_type == media_type)
    if q:
        pattern = f"%{q.strip()}%"
        query = query.filter(
            or_(
                AnalysisSession.title.ilike(pattern),
                AnalysisSession.original_filename.ilike(pattern),
                AnalysisSession.summary_verdict.ilike(pattern),
            )
        )
    total = query.count()
    items = query.order_by(desc(AnalysisSession.created_at)).limit(limit).all()
    return AnalysisListResponse(
        items=[to_summary_dto(s) for s in items],
        total=total,
    )


@router.get("/api/analyses/{analysis_id}", response_model=AnalysisDetailDTO, tags=["History"])
def get_analysis(
    analysis_id: str,
    request: Request,
    db: Session = Depends(get_db),
):
    ws_id = require_workspace_id(request)
    if not ws_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    session = (
        db.query(AnalysisSession)
        .filter(AnalysisSession.id == analysis_id, AnalysisSession.workspace_id == ws_id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    return to_detail_dto(session)


@router.patch("/api/analyses/{analysis_id}", response_model=AnalysisDetailDTO, tags=["History"])
def rename_analysis(
    analysis_id: str,
    payload: RenameSessionRequest,
    request: Request,
    db: Session = Depends(get_db),
):
    ws_id = require_workspace_id(request)
    if not ws_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    session = (
        db.query(AnalysisSession)
        .filter(AnalysisSession.id == analysis_id, AnalysisSession.workspace_id == ws_id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    session.title = payload.title.strip()
    session.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(session)
    return to_detail_dto(session)


@router.delete("/api/analyses/{analysis_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["History"])
def delete_analysis(
    analysis_id: str,
    request: Request,
    db: Session = Depends(get_db),
):
    ws_id = require_workspace_id(request)
    if not ws_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    session = (
        db.query(AnalysisSession)
        .filter(AnalysisSession.id == analysis_id, AnalysisSession.workspace_id == ws_id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")

    # Delete persisted media & visualizations directory
    storage_service.delete_prefix(f"{ws_id}/{analysis_id}")
    db.delete(session)
    db.commit()
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/api/analyses/{analysis_id}/media", tags=["Media"])
def get_analysis_media(
    analysis_id: str,
    asset: str = Query(default="original"),
    request: Request = None,
    db: Session = Depends(get_db),
):
    ws_id = require_workspace_id(request)
    if not ws_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media not found.")
    session = (
        db.query(AnalysisSession)
        .filter(AnalysisSession.id == analysis_id, AnalysisSession.workspace_id == ws_id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Media not found.")

    storage_key: Optional[str] = None
    media_type_hdr: Optional[str] = None

    if asset == "original":
        storage_key = session.media_storage_key
        media_type_hdr = session.media_mime_type
    elif asset.startswith("ev_"):
        ev_id = asset[3:]
        ev = (
            db.query(ForensicEvidence)
            .filter(ForensicEvidence.id == ev_id, ForensicEvidence.analysis_id == analysis_id)
            .first()
        )
        if ev:
            storage_key = ev.visualization_key
            media_type_hdr = "image/png"
    elif asset.startswith("seg_frame_"):
        seg_id = asset[10:]
        seg = (
            db.query(VideoSegment)
            .filter(VideoSegment.id == seg_id, VideoSegment.analysis_id == analysis_id)
            .first()
        )
        if seg:
            storage_key = seg.representative_frame_key
            media_type_hdr = "image/jpeg"
    elif asset.startswith("seg_hm_"):
        seg_id = asset[7:]
        seg = (
            db.query(VideoSegment)
            .filter(VideoSegment.id == seg_id, VideoSegment.analysis_id == analysis_id)
            .first()
        )
        if seg:
            storage_key = seg.representative_heatmap_key
            media_type_hdr = "image/png"

    if not storage_key:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Requested media asset not found.")

    file_path = storage_service.get_path(storage_key)
    if not file_path:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Stored asset file missing.")

    guessed = media_type_hdr or mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    return FileResponse(
        path=str(file_path),
        media_type=guessed,
        headers={"Cache-Control": "private, max-age=3600"},
    )


@router.get("/api/analyses/{analysis_id}/report", tags=["Reports"])
def download_report(
    analysis_id: str,
    request: Request,
    db: Session = Depends(get_db),
):
    ws_id = require_workspace_id(request)
    if not ws_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    session = (
        db.query(AnalysisSession)
        .filter(AnalysisSession.id == analysis_id, AnalysisSession.workspace_id == ws_id)
        .first()
    )
    if not session:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    if session.status != "completed":
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="PDF report can only be generated for completed analyses.",
        )

    report_code = f"TP-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    pdf_bytes = generate_forensic_pdf(session, report_code=report_code)

    db.add(
        ReportRecord(
            analysis_id=session.id,
            report_code=report_code,
            file_size_bytes=len(pdf_bytes),
        )
    )
    db.commit()

    safe_dl = f"TRUEPIXEL_Report_{session.id[:8]}.pdf"
    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_dl}"',
            "X-TruePixel-Report-ID": report_code,
        },
    )
