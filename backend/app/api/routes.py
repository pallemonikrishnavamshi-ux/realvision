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
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import (
    ALLOWED_AUDIO_EXTENSIONS,
    ALLOWED_IMAGE_EXTENSIONS,
    ALLOWED_VIDEO_EXTENSIONS,
    get_or_create_workspace_id,
    require_workspace_id,
    verify_audio_signature,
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
    ReanalyzeResponseDTO,
    RenameSessionRequest,
    RevisionsResponseDTO,
    TitleCheckResponse,
)
from app.services.analysis_service import (
    DuplicateTitleError,
    enqueue_video_analysis,
    get_revision_history,
    reanalyze_session,
    run_audio_analysis,
    run_image_analysis,
    to_detail_dto,
    to_summary_dto,
)
from app.services.naming import (
    DUPLICATE_TITLE_MESSAGE,
    clean_display_title,
    get_existing_norm_titles,
    normalize_title,
    suggest_available_titles,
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
        "storage_backend": settings.storage_backend,
        "engines": {
            "pixel_dna": settings.pixel_dna_version,
            "video_dna": settings.video_dna_version,
            "audio_dna": settings.audio_dna_version,
            "decision_engine": settings.decision_engine_version,
            "preprocessing": settings.preprocessing_version,
            "sync_dna": "unavailable",
        },
        "capabilities": {
            "analysis_modes": ["standard", "advanced"],
            "face_detector": "opencv_yunet_2023mar",
            "regional_secondary_verifier": settings.enable_regional_secondary_verifier,
            "pixel_forgery_localization": "unsupported_pending_gpu",
            "lip_sync_detection": "unavailable",
        },
        "limits": {
            "max_image_size_mb": settings.max_image_size_mb,
            "max_video_size_mb": settings.max_video_size_mb,
            "max_video_duration_seconds": settings.max_video_duration_seconds,
            "video_sample_fps": settings.video_sample_fps,
            "max_concurrent_video_jobs": settings.max_concurrent_video_jobs,
            "audio_enabled": settings.audio_enabled,
            "max_audio_size_mb": settings.max_audio_size_mb,
            "max_audio_duration_seconds": settings.max_audio_duration_seconds,
        },
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/api/health/readiness", tags=["Health"])
def health_readiness(db: Session = Depends(get_db)) -> Dict[str, Any]:
    """Safe readiness check: DB connectivity, storage backend type, and release versions (zero secrets)."""
    from sqlalchemy import text

    settings = get_settings()
    db_ok = False
    try:
        db.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        db_ok = False

    return {
        "status": "ready" if db_ok else "degraded",
        "service": settings.app_name,
        "version": settings.app_version,
        "database_connected": db_ok,
        "storage_backend": settings.storage_backend,
        "engines": {
            "pixel_dna": settings.pixel_dna_version,
            "video_dna": settings.video_dna_version,
            "audio_dna": settings.audio_dna_version,
            "decision_engine": settings.decision_engine_version,
            "preprocessing": settings.preprocessing_version,
            "sync_dna": "unavailable",
        },
        "models_status": model_registry.get_health_status(),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }


@router.get("/health/models", tags=["Health"])
def health_models() -> Dict[str, Any]:
    return model_registry.get_health_status()


@router.get("/api/models", tags=["Models"])
def list_models() -> Dict[str, Any]:
    from app.audio.pipeline import get_audio_model_info
    models = list(model_registry.get_models_info())
    if get_settings().audio_enabled:
        models.append(get_audio_model_info())
    return {"models": models}


@router.get("/api/models/performance", tags=["Models"])
def get_model_performance() -> Dict[str, Any]:
    """
    Returns genuine evaluation metrics loaded strictly from saved JSON artifacts
    in `evaluation/metrics/`. Never fabricates scores.
    """
    from app.audio.pipeline import get_audio_model_info

    settings = get_settings()
    metrics_dir = Path(settings.eval_metrics_dir)
    models_info = list(model_registry.get_models_info())
    if settings.audio_enabled:
        models_info.append(get_audio_model_info())

    audio_artifact = metrics_dir / "audio_model_comparison.json"
    audio_eval = None
    if audio_artifact.exists():
        try:
            audio_eval = json.loads(audio_artifact.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read audio evaluation artifact: %s", exc)

    ram_artifact = metrics_dir / "phase3_ram_and_fps_audit.json"
    ram_audit = None
    if ram_artifact.exists():
        try:
            ram_audit = json.loads(ram_artifact.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read RAM audit artifact: %s", exc)

    audio_cal_artifact = metrics_dir / "gustking_xlsr_calibration.json"
    audio_cal = None
    if audio_cal_artifact.exists():
        try:
            audio_cal = json.loads(audio_cal_artifact.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Failed to read audio calibration artifact: %s", exc)

    artifact_path = metrics_dir / "latest_evaluation.json"
    if artifact_path.exists():
        try:
            data = json.loads(artifact_path.read_text(encoding="utf-8"))
            data["live_models"] = models_info
            data["audio_evaluation"] = audio_eval
            data["audio_calibration"] = audio_cal
            data["ram_audit"] = ram_audit
            return data
        except Exception as exc:
            logger.warning("Failed to read evaluation artifact: %s", exc)

    return {
        "evaluated": False,
        "generated_at": None,
        "dataset": None,
        "models": [],
        "live_models": models_info,
        "audio_evaluation": audio_eval,
        "ram_audit": ram_audit,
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
    title: Optional[str] = Query(default=None, max_length=200),
    analysis_mode: str = Query(default="standard", pattern="^(standard|advanced)$"),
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
            custom_title=title,
            analysis_mode=analysis_mode,
        )
    except DuplicateTitleError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "DUPLICATE_TITLE",
                "message": DUPLICATE_TITLE_MESSAGE,
                "suggestions": exc.suggestions,
            },
        ) from exc
    except IntegrityError as exc:
        db.rollback()
        existing = get_existing_norm_titles(db, ws_id)
        suggestions = suggest_available_titles(title or file.filename or "Image", "image", existing)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "DUPLICATE_TITLE", "message": DUPLICATE_TITLE_MESSAGE, "suggestions": suggestions},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if session.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=session.error_message or "Image inference failed.",
        )
    return to_detail_dto(session, db=db)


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
    title: Optional[str] = Query(default=None, max_length=200),
    analyze_audio: bool = Query(default=True),
    analysis_mode: str = Query(default="standard", pattern="^(standard|advanced)$"),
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
            custom_title=title,
            analyze_audio=analyze_audio,
            analysis_mode=analysis_mode,
        )
    except DuplicateTitleError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "DUPLICATE_TITLE",
                "message": DUPLICATE_TITLE_MESSAGE,
                "suggestions": exc.suggestions,
            },
        ) from exc
    except IntegrityError as exc:
        db.rollback()
        existing = get_existing_norm_titles(db, ws_id)
        suggestions = suggest_available_titles(title or file.filename or "Video", "video", existing)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "DUPLICATE_TITLE", "message": DUPLICATE_TITLE_MESSAGE, "suggestions": suggestions},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return JobStatusDTO(
        job_id=session.id,
        analysis_id=session.id,
        status=session.status,
        progress=session.progress,
        stage=session.progress_stage,
        error_message=session.error_message,
        analysis=to_detail_dto(session, db=db),
    )


@router.post(
    "/api/analysis/audio",
    response_model=AnalysisDetailDTO,
    status_code=status.HTTP_201_CREATED,
    tags=["Analysis"],
)
async def analyze_audio(
    request: Request,
    response: Response,
    file: UploadFile = File(...),
    title: Optional[str] = Query(default=None, max_length=200),
    analysis_mode: str = Query(default="standard", pattern="^(standard|advanced)$"),
    db: Session = Depends(get_db),
):
    settings = get_settings()
    if not settings.audio_enabled:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Audio deepfake detection is currently disabled.",
        )
    ws_id, _ = get_or_create_workspace_id(request, response)

    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported audio format '{ext}'. Allowed: {', '.join(sorted(ALLOWED_AUDIO_EXTENSIONS))}.",
        )

    raw = await file.read(settings.max_audio_bytes + 1)
    if len(raw) == 0:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Uploaded audio file is empty.")
    if len(raw) > settings.max_audio_bytes:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"Audio exceeds maximum size of {settings.max_audio_size_mb} MB.",
        )

    if verify_audio_signature(raw) is None:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="File content does not match a valid audio signature (WAV, MP3, FLAC, M4A, or OGG).",
        )

    try:
        session = run_audio_analysis(
            db=db,
            workspace_id=ws_id,
            original_filename=file.filename or "audio.wav",
            content_type=file.content_type or "audio/wav",
            raw_bytes=raw,
            custom_title=title,
            analysis_mode=analysis_mode,
        )
    except DuplicateTitleError as exc:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "DUPLICATE_TITLE", "message": DUPLICATE_TITLE_MESSAGE, "suggestions": exc.suggestions},
        ) from exc
    except IntegrityError as exc:
        db.rollback()
        existing = get_existing_norm_titles(db, ws_id)
        suggestions = suggest_available_titles(title or file.filename or "Audio", "audio", existing)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={"code": "DUPLICATE_TITLE", "message": DUPLICATE_TITLE_MESSAGE, "suggestions": suggestions},
        ) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    if session.status == "failed":
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=session.error_message or "Audio inference failed.",
        )
    return to_detail_dto(session, db=db)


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


@router.get("/api/analyses/check-title", response_model=TitleCheckResponse, tags=["History"])
def check_analysis_title(
    title: str = Query(..., min_length=1, max_length=200),
    media_type: str = Query(default="image", pattern="^(image|video|audio)$"),
    exclude_id: Optional[str] = Query(default=None),
    request: Request = None,
    response: Response = None,
    db: Session = Depends(get_db),
):
    ws_id, _ = get_or_create_workspace_id(request, response)
    cleaned = clean_display_title(title)
    norm = normalize_title(cleaned)
    if not norm:
        return TitleCheckResponse(
            available=False,
            normalized_title="",
            message="Analysis name cannot be empty.",
            suggestions=[],
        )
    existing = get_existing_norm_titles(db, ws_id, exclude_id=exclude_id)
    if norm in existing:
        suggestions = suggest_available_titles(cleaned, media_type, existing)
        return TitleCheckResponse(
            available=False,
            normalized_title=norm,
            message=DUPLICATE_TITLE_MESSAGE,
            suggestions=suggestions,
        )
    return TitleCheckResponse(available=True, normalized_title=norm)


@router.get("/api/analyses", response_model=AnalysisListResponse, tags=["History"])
def list_analyses(
    request: Request,
    response: Response,
    q: Optional[str] = Query(default=None, max_length=120),
    media_type: Optional[str] = Query(default=None, pattern="^(image|video|audio)$"),
    limit: int = Query(default=100, ge=1, le=200),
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
    items = query.order_by(desc(AnalysisSession.updated_at), desc(AnalysisSession.created_at)).limit(limit).all()
    return AnalysisListResponse(
        items=[to_summary_dto(s, db=db) for s in items],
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
    return to_detail_dto(session, db=db)


@router.get("/api/analyses/{analysis_id}/revisions", response_model=RevisionsResponseDTO, tags=["History"])
def list_analysis_revisions(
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
    return get_revision_history(db=db, workspace_id=ws_id, session=session)


@router.post("/api/analyses/{analysis_id}/reanalyze", response_model=ReanalyzeResponseDTO, tags=["Analysis"])
def trigger_reanalysis(
    analysis_id: str,
    request: Request,
    analysis_mode: str = Query(default="standard", pattern="^(standard|advanced)$"),
    db: Session = Depends(get_db),
):
    ws_id = require_workspace_id(request)
    if not ws_id:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")
    source = (
        db.query(AnalysisSession)
        .filter(AnalysisSession.id == analysis_id, AnalysisSession.workspace_id == ws_id)
        .first()
    )
    if not source:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Analysis not found.")

    try:
        new_session = reanalyze_session(db=db, workspace_id=ws_id, source_session=source, analysis_mode=analysis_mode)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    mode = "sync" if new_session.media_type in ("image", "audio") else "async"
    return ReanalyzeResponseDTO(
        mode=mode,
        job_id=new_session.id,
        analysis_id=new_session.id,
        status=new_session.status,
        progress=new_session.progress,
        stage=new_session.progress_stage,
        analysis=to_detail_dto(new_session, db=db) if mode == "sync" or new_session.status in ("completed", "failed") else None,
    )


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

    cleaned = clean_display_title(payload.title, fallback="")
    if not cleaned:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Analysis name cannot be empty.")
    norm = normalize_title(cleaned)

    existing = get_existing_norm_titles(db, ws_id, exclude_id=session.id)
    if norm in existing:
        suggestions = suggest_available_titles(cleaned, session.media_type, existing)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "DUPLICATE_TITLE",
                "message": DUPLICATE_TITLE_MESSAGE,
                "suggestions": suggestions,
            },
        )

    session.title = cleaned
    session.normalized_title = norm
    session.updated_at = datetime.now(timezone.utc)
    try:
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        existing = get_existing_norm_titles(db, ws_id, exclude_id=session.id)
        suggestions = suggest_available_titles(cleaned, session.media_type, existing)
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail={
                "code": "DUPLICATE_TITLE",
                "message": DUPLICATE_TITLE_MESSAGE,
                "suggestions": suggestions,
            },
        ) from exc
    db.refresh(session)
    return to_detail_dto(session, db=db)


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
    ws_id = require_workspace_id(request, allow_query=True)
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

    report_code = f"RV-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6].upper()}"
    pdf_bytes = generate_forensic_pdf(session, report_code=report_code)

    db.add(
        ReportRecord(
            analysis_id=session.id,
            report_code=report_code,
            file_size_bytes=len(pdf_bytes),
        )
    )
    db.commit()

    safe_dl = f"REALVISION_Report_{session.id[:8]}.pdf"
    return StreamingResponse(
        iter([pdf_bytes]),
        media_type="application/pdf",
        headers={
            "Content-Disposition": f'attachment; filename="{safe_dl}"',
            "X-RealVision-Report-ID": report_code,
        },
    )
