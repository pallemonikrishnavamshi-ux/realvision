"""Core analysis orchestration service (image analysis, background video jobs, DTO mapping)."""

import hashlib
import io
import logging
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
from PIL import Image, ImageOps
from sqlalchemy.orm import Session

from app.core.config import get_settings
from app.core.security import generate_safe_storage_name, sanitize_filename
from app.database.models import (
    AnalysisResult,
    AnalysisSession,
    ForensicEvidence,
    VideoSegment,
)
from app.database.session import SessionLocal
from app.forensics.ela import compute_ela
from app.forensics.exif import extract_exif
from app.forensics.explain import build_image_explanation
from app.forensics.fft import compute_fft
from app.forensics.noise import compute_noise_consistency
from app.ml.registry import model_registry
from app.schemas.analysis import (
    AnalysisDetailDTO,
    AnalysisResultDTO,
    AnalysisSummaryDTO,
    ForensicEvidenceDTO,
    RevisionEntryDTO,
    RevisionsResponseDTO,
    VideoSegmentDTO,
)
from app.services.naming import (
    DUPLICATE_TITLE_MESSAGE,
    clean_display_title,
    get_existing_norm_titles,
    next_auto_title,
    next_revision_title,
    normalize_title,
    suggest_available_titles,
)
from app.services.storage import storage_service
from app.video.pipeline import (
    aggregate_segments,
    classify_frame_category,
    detect_scene_boundaries,
    encode_thumbnail_jpeg,
    extract_frame_at_timestamp,
    inspect_video_metadata,
    probe_and_extract_audio,
    sample_video_frames,
)

logger = logging.getLogger(__name__)

_settings = get_settings()
_VIDEO_SEMAPHORE = threading.Semaphore(max(1, _settings.max_concurrent_video_jobs))


def _media_url(analysis_id: str, kind: str) -> str:
    return f"/api/analyses/{analysis_id}/media?asset={kind}"


class DuplicateTitleError(Exception):
    """Raised when a user explicitly submits a title that already exists in their workspace."""

    def __init__(self, title: str, suggestions: List[str]):
        super().__init__(DUPLICATE_TITLE_MESSAGE)
        self.title = title
        self.suggestions = suggestions


def _compute_revision_count(db: Optional[Session], session: AnalysisSession) -> int:
    root_id = session.root_analysis_id or session.id
    if db is None:
        return max(1, session.revision_number or 1)
    try:
        return max(
            1,
            db.query(AnalysisSession)
            .filter(
                AnalysisSession.workspace_id == session.workspace_id,
                AnalysisSession.root_analysis_id == root_id,
            )
            .count(),
        )
    except Exception:
        return max(1, session.revision_number or 1)


def to_summary_dto(session: AnalysisSession, db: Optional[Session] = None) -> AnalysisSummaryDTO:
    thumb_url = None
    if session.media_type == "image" and session.media_storage_key:
        thumb_url = _media_url(session.id, "original")
    elif session.media_type == "video" and session.video_segments:
        # Prefer first suspicious segment thumbnail, else first segment thumbnail
        susp = next(
            (s for s in session.video_segments if s.category in ("ai_generated", "facial_manipulation") and s.representative_frame_key),
            None,
        )
        chosen = susp or next((s for s in session.video_segments if s.representative_frame_key), None)
        if chosen:
            thumb_url = _media_url(session.id, f"seg_frame_{chosen.id}")

    primary_res = next(
        (r for r in (session.results or []) if r.task in ("ai_generated", "audio_deepfake")),
        (session.results[0] if session.results else None),
    )
    has_media = bool(session.media_storage_key and storage_service.get_path(session.media_storage_key))

    return AnalysisSummaryDTO(
        id=session.id,
        title=session.title,
        media_type=session.media_type,
        original_filename=session.original_filename,
        file_size_bytes=session.file_size_bytes,
        status=session.status,
        progress=session.progress,
        progress_stage=session.progress_stage,
        summary_verdict=session.summary_verdict,
        summary_confidence=session.summary_confidence,
        thumbnail_url=thumb_url,
        parent_analysis_id=session.parent_analysis_id,
        root_analysis_id=session.root_analysis_id or session.id,
        revision_number=max(1, session.revision_number or 1),
        revision_count=_compute_revision_count(db, session),
        has_original_media=has_media,
        model_version_summary=primary_res.model_version if primary_res else None,
        created_at=session.created_at,
        updated_at=session.updated_at,
    )


def to_detail_dto(session: AnalysisSession, db: Optional[Session] = None) -> AnalysisDetailDTO:
    base = to_summary_dto(session, db=db)
    results = [
        AnalysisResultDTO(
            id=r.id,
            task=r.task,
            model_name=r.model_name,
            model_version=r.model_version,
            status=r.status,
            prediction=r.prediction,
            confidence=r.confidence,
            threshold=r.threshold,
            inference_duration_ms=r.inference_duration_ms,
            result_data=r.result_data,
        )
        for r in session.results
    ]
    evidence_items = [
        ForensicEvidenceDTO(
            id=e.id,
            evidence_type=e.evidence_type,
            label=e.label,
            measurements=e.measurements,
            visualization_url=_media_url(session.id, f"ev_{e.id}") if e.visualization_key else None,
            explanation=e.explanation,
        )
        for e in session.evidence_items
    ]
    video_segments = [
        VideoSegmentDTO(
            id=s.id,
            start_time_s=s.start_time_s,
            end_time_s=s.end_time_s,
            category=s.category,
            frame_count=s.frame_count,
            avg_ai_score=s.avg_ai_score,
            avg_deepfake_score=s.avg_deepfake_score,
            max_score=s.max_score,
            representative_frame_url=_media_url(session.id, f"seg_frame_{s.id}") if s.representative_frame_key else None,
            representative_heatmap_url=_media_url(session.id, f"seg_hm_{s.id}") if s.representative_heatmap_key else None,
            representative_timestamp_s=s.representative_timestamp_s,
            notes=s.notes,
        )
        for s in session.video_segments
    ]
    return AnalysisDetailDTO(
        **base.model_dump(),
        media_url=_media_url(session.id, "original") if session.media_storage_key else None,
        media_mime_type=session.media_mime_type,
        metadata_json=session.metadata_json,
        error_message=session.error_message,
        explanation_json=session.explanation_json,
        results=results,
        evidence_items=evidence_items,
        video_segments=video_segments,
        has_report=len(session.reports) > 0,
    )


def _resolve_upload_title(
    db: Session,
    workspace_id: str,
    media_type: str,
    safe_orig: str,
    custom_title: Optional[str],
    fallback_label: str,
    root_analysis_id: Optional[str] = None,
    revision_number: int = 1,
    root_title: Optional[str] = None,
) -> str:
    existing = get_existing_norm_titles(db, workspace_id)
    if custom_title and custom_title.strip():
        cleaned = clean_display_title(custom_title, fallback=fallback_label)
        if normalize_title(cleaned) in existing:
            suggestions = suggest_available_titles(cleaned, media_type, existing)
            raise DuplicateTitleError(cleaned, suggestions)
        return cleaned

    if root_analysis_id and revision_number > 1 and root_title:
        return next_revision_title(root_title, revision_number, existing)

    raw_stem = Path(safe_orig).stem.replace("_", " ").replace("-", " ").strip()
    base_title = clean_display_title(raw_stem, fallback=fallback_label)
    return next_auto_title(base_title, existing)


def run_image_analysis(
    db: Session,
    workspace_id: str,
    original_filename: str,
    content_type: str,
    raw_bytes: bytes,
    custom_title: Optional[str] = None,
    parent_analysis_id: Optional[str] = None,
    root_analysis_id: Optional[str] = None,
    revision_number: int = 1,
    root_title: Optional[str] = None,
    analysis_mode: str = "standard",
) -> AnalysisSession:
    safe_orig = sanitize_filename(original_filename)
    mode = "advanced" if (analysis_mode or "").lower() == "advanced" else "standard"
    analysis_id = uuid.uuid4().hex
    storage_key = f"{workspace_id}/{analysis_id}/{generate_safe_storage_name(safe_orig)}"

    # Decode & verify image integrity before persisting
    try:
        pil_raw = Image.open(io.BytesIO(raw_bytes))
        pil_raw.load()
        orig_format = (pil_raw.format or "unknown").upper()
        # Extract EXIF before applying transpose / converting
        exif_stats, exif_expl = extract_exif(pil_raw, file_size_bytes=len(raw_bytes))
        pil_img = ImageOps.exif_transpose(pil_raw).convert("RGB")
        pil_img.format = orig_format
    except Exception as exc:
        raise ValueError(f"Invalid or corrupted image file: {exc}") from exc

    title = _resolve_upload_title(
        db=db,
        workspace_id=workspace_id,
        media_type="image",
        safe_orig=safe_orig,
        custom_title=custom_title,
        fallback_label="Image Analysis",
        root_analysis_id=root_analysis_id,
        revision_number=revision_number,
        root_title=root_title,
    )
    storage_service.save_bytes(storage_key, raw_bytes)

    settings_img = get_settings()
    session = AnalysisSession(
        id=analysis_id,
        workspace_id=workspace_id,
        title=title,
        normalized_title=normalize_title(title),
        media_type="image",
        original_filename=safe_orig,
        media_storage_key=storage_key,
        media_mime_type=content_type or f"image/{orig_format.lower()}",
        file_size_bytes=len(raw_bytes),
        metadata_json={
            "width": pil_img.width,
            "height": pil_img.height,
            "format": orig_format,
            "mode": pil_raw.mode,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "analysis_mode": mode,
            "pixel_dna_version": settings_img.pixel_dna_version,
            "decision_engine_version": settings_img.decision_engine_version,
            "preprocessing_version": settings_img.preprocessing_version,
        },
        parent_analysis_id=parent_analysis_id,
        root_analysis_id=root_analysis_id or analysis_id,
        revision_number=max(1, revision_number),
        status="processing",
        progress=15,
        progress_stage="Running AI-generated image detector...",
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    try:
        # 1. Global AI-generated image detector (SMOGY Swin-Base or configured backend)
        ai_res, ai_hm_bytes, ai_ov_bytes = model_registry.predict_ai_generated(
            pil_img, with_heatmap=True, use_aspect_crops=(mode == "advanced")
        )
        db.add(AnalysisResult(analysis_id=session.id, **ai_res))

        # 2. Multi-scale overlapping patch + person-region scan with secondary CF verification
        reg_map_bytes, reg_stats = model_registry.run_regional_and_person_analysis(pil_img, analysis_mode=mode)

        # 3. Facial deepfake detector (EfficientNet-B4, gated by YuNet 5-landmark quality check)
        df_res, df_hm_bytes, df_ov_bytes = model_registry.predict_facial_deepfake(pil_img, with_heatmap=True)
        db.add(AnalysisResult(analysis_id=session.id, **df_res))

        # If BOTH neural detectors failed to load, fail explicitly instead of pretending success
        if ai_res["status"] == "unavailable" and df_res["status"] == "unavailable":
            session.status = "failed"
            session.progress = 0
            session.progress_stage = "Model inference unavailable"
            session.error_message = (
                "No ML detectors could be loaded. Check server connectivity/weights cache. "
                f"AI-Gen error: {ai_res['result_data'].get('error')} | "
                f"Deepfake error: {df_res['result_data'].get('error')}"
            )
            db.commit()
            db.refresh(session)
            return session

        # Store genuine model attribution visualizations
        if ai_hm_bytes:
            k_hm = f"{workspace_id}/{analysis_id}/ai_heatmap.png"
            storage_service.save_bytes(k_hm, ai_hm_bytes)
            db.add(
                ForensicEvidence(
                    analysis_id=session.id,
                    evidence_type="ai_heatmap",
                    label="AI Detector Patch Attribution Heatmap",
                    measurements={"method": "vit_gradient_weighted_patch_attribution"},
                    visualization_key=k_hm,
                    explanation=(
                        f"Gradient-weighted spatial attribution from {ai_res['model_name']}. "
                        "Highlights regions contributing most strongly to the model's prediction; "
                        "does not independently prove manipulation."
                    ),
                )
            )
        if ai_ov_bytes:
            k_ov = f"{workspace_id}/{analysis_id}/ai_heatmap_overlay.png"
            storage_service.save_bytes(k_ov, ai_ov_bytes)
            db.add(
                ForensicEvidence(
                    analysis_id=session.id,
                    evidence_type="ai_heatmap_overlay",
                    label="AI Detector Attribution Overlay",
                    measurements={"method": "vit_gradient_weighted_patch_attribution", "alpha": 0.45},
                    visualization_key=k_ov,
                    explanation="Attribution heatmap blended over the original image for spatial localization review.",
                )
            )

        if df_hm_bytes:
            k_dfhm = f"{workspace_id}/{analysis_id}/face_gradcam.png"
            storage_service.save_bytes(k_dfhm, df_hm_bytes)
            db.add(
                ForensicEvidence(
                    analysis_id=session.id,
                    evidence_type="face_gradcam",
                    label="Facial Deepfake Grad-CAM Heatmap",
                    measurements={
                        "method": "cnn_gradcam_conv_head",
                        "primary_face_bbox": df_res["result_data"].get("primary_face_bbox"),
                    },
                    visualization_key=k_dfhm,
                    explanation=(
                        "Classic convolutional Grad-CAM from EfficientNet-B4's final `conv_head` layer "
                        "computed on the detected face crop and projected onto the original image."
                    ),
                )
            )
        if df_ov_bytes:
            k_dfov = f"{workspace_id}/{analysis_id}/face_gradcam_overlay.png"
            storage_service.save_bytes(k_dfov, df_ov_bytes)
            db.add(
                ForensicEvidence(
                    analysis_id=session.id,
                    evidence_type="face_gradcam_overlay",
                    label="Facial Deepfake Grad-CAM Overlay",
                    measurements={"method": "cnn_gradcam_conv_head", "alpha": 0.45},
                    visualization_key=k_dfov,
                    explanation="Facial Grad-CAM heatmap blended over the original image.",
                )
            )

        if reg_map_bytes and reg_stats.get("enabled"):
            k_reg = f"{workspace_id}/{analysis_id}/regional_score_map.png"
            storage_service.save_bytes(k_reg, reg_map_bytes)
            db.add(
                ForensicEvidence(
                    analysis_id=session.id,
                    evidence_type="regional_score_map",
                    label="Multi-Scale Regional Detector Score Map",
                    measurements=reg_stats,
                    visualization_key=k_reg,
                    explanation=(
                        f"Overlapping patch scan ({reg_stats.get('tiles_analyzed', 0)} tiles) plus "
                        f"person-region cropping ({reg_stats.get('persons_located', 0)} person(s) located via SSDLite MobileNetV3). "
                        f"Flagged {reg_stats.get('flagged_region_count', 0)} elevated region(s) above threshold "
                        f"{reg_stats.get('threshold', 0.45):.2f}. Regional detector scores are distinct from Grad-CAM "
                        "and pixel-level manipulation masks."
                    ),
                )
            )

        # 4. Traditional Digital Image Forensics
        ela_bytes, ela_stats, ela_expl = compute_ela(pil_img)
        k_ela = f"{workspace_id}/{analysis_id}/ela.png"
        storage_service.save_bytes(k_ela, ela_bytes)
        db.add(
            ForensicEvidence(
                analysis_id=session.id,
                evidence_type="ela",
                label="Error Level Analysis (ELA)",
                measurements=ela_stats,
                visualization_key=k_ela,
                explanation=ela_expl,
            )
        )

        fft_bytes, fft_stats, fft_expl = compute_fft(pil_img)
        k_fft = f"{workspace_id}/{analysis_id}/fft.png"
        storage_service.save_bytes(k_fft, fft_bytes)
        db.add(
            ForensicEvidence(
                analysis_id=session.id,
                evidence_type="fft",
                label="2D FFT Frequency Spectrum",
                measurements=fft_stats,
                visualization_key=k_fft,
                explanation=fft_expl,
            )
        )

        noise_bytes, noise_stats, noise_expl = compute_noise_consistency(pil_img)
        k_noise = f"{workspace_id}/{analysis_id}/noise_map.png"
        storage_service.save_bytes(k_noise, noise_bytes)
        db.add(
            ForensicEvidence(
                analysis_id=session.id,
                evidence_type="noise_consistency",
                label="Local Noise Residual Consistency",
                measurements=noise_stats,
                visualization_key=k_noise,
                explanation=noise_expl,
            )
        )

        db.add(
            ForensicEvidence(
                analysis_id=session.id,
                evidence_type="exif",
                label="EXIF Metadata Integrity",
                measurements=exif_stats,
                visualization_key=None,
                explanation=exif_expl,
            )
        )

        # 5. Grounded deterministic explanation
        explanation = build_image_explanation(
            ai_result=ai_res,
            deepfake_result=df_res,
            ela_stats=ela_stats,
            fft_stats=fft_stats,
            exif_stats=exif_stats,
            noise_stats=noise_stats,
            regional_stats=reg_stats,
        )

        session.summary_verdict = explanation["verdict"]
        session.summary_confidence = explanation["summary_score"]
        session.explanation_json = explanation
        session.status = "completed"
        session.progress = 100
        session.progress_stage = "Completed"
        session.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(session)
        return session

    except Exception as exc:
        logger.exception("Image analysis failed for %s: %s", analysis_id, exc)
        session.status = "failed"
        session.progress = 0
        session.progress_stage = "Failed"
        session.error_message = str(exc)
        db.commit()
        db.refresh(session)
        return session


def enqueue_video_analysis(
    db: Session,
    workspace_id: str,
    original_filename: str,
    content_type: str,
    raw_bytes: bytes,
    custom_title: Optional[str] = None,
    parent_analysis_id: Optional[str] = None,
    root_analysis_id: Optional[str] = None,
    revision_number: int = 1,
    root_title: Optional[str] = None,
    analyze_audio: bool = True,
    analysis_mode: str = "standard",
) -> AnalysisSession:
    settings = get_settings()
    mode = "advanced" if (analysis_mode or "").lower() == "advanced" else "standard"
    safe_orig = sanitize_filename(original_filename)
    analysis_id = uuid.uuid4().hex
    storage_key = f"{workspace_id}/{analysis_id}/{generate_safe_storage_name(safe_orig)}"

    # Validate title uniqueness before writing media files
    title = _resolve_upload_title(
        db=db,
        workspace_id=workspace_id,
        media_type="video",
        safe_orig=safe_orig,
        custom_title=custom_title,
        fallback_label="Video Analysis",
        root_analysis_id=root_analysis_id,
        revision_number=revision_number,
        root_title=root_title,
    )

    # Write temporarily to validate codec & duration before accepting job
    tmp_path = Path(settings.tmp_dir) / f"{analysis_id}_{generate_safe_storage_name(safe_orig)}"
    tmp_path.write_bytes(raw_bytes)
    try:
        vmeta = inspect_video_metadata(tmp_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if vmeta["duration_s"] > settings.max_video_duration_seconds:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Video duration ({vmeta['duration_s']:.1f}s) exceeds the maximum allowed "
            f"{settings.max_video_duration_seconds} seconds."
        )

    storage_service.save_file(storage_key, tmp_path)

    dur = float(vmeta["duration_s"])
    if mode == "advanced":
        adaptive_fps = settings.video_advanced_short_fps if dur <= 12.0 else (2.0 if dur <= 30.0 else 1.5)
    else:
        adaptive_fps = settings.video_adaptive_short_fps if dur <= 10.0 else settings.video_sample_fps

    session = AnalysisSession(
        id=analysis_id,
        workspace_id=workspace_id,
        title=title,
        normalized_title=normalize_title(title),
        media_type="video",
        original_filename=safe_orig,
        media_storage_key=storage_key,
        media_mime_type=content_type or "video/mp4",
        file_size_bytes=len(raw_bytes),
        metadata_json={
            **vmeta,
            "sha256": hashlib.sha256(raw_bytes).hexdigest(),
            "analysis_mode": mode,
            "video_dna_version": settings.video_dna_version,
            "sample_fps": adaptive_fps,
            "analyze_audio_requested": bool(analyze_audio),
            "analyzed_frames": 0,
            "suspicious_duration_s": 0.0,
        },
        parent_analysis_id=parent_analysis_id,
        root_analysis_id=root_analysis_id or analysis_id,
        revision_number=max(1, revision_number),
        status="pending",
        progress=5,
        progress_stage="Queued for adaptive frame extraction...",
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    # Spawn background worker thread
    worker = threading.Thread(
        target=_run_video_job,
        args=(analysis_id, workspace_id, tmp_path, vmeta, bool(analyze_audio), mode),
        daemon=True,
        name=f"realvision-video-{analysis_id[:8]}",
    )
    worker.start()
    return session


def _run_video_job(
    analysis_id: str,
    workspace_id: str,
    tmp_path: Path,
    vmeta: Dict[str, object],
    analyze_audio: bool = True,
    analysis_mode: str = "standard",
) -> None:
    settings = get_settings()
    acquired = _VIDEO_SEMAPHORE.acquire(blocking=True)
    db = SessionLocal()
    try:
        session = db.get(AnalysisSession, analysis_id)
        if not session:
            return

        session.status = "processing"
        session.progress = 10
        session.progress_stage = "Extracting adaptive sampled frames..."
        db.commit()

        dur = float(vmeta.get("duration_s", 0.0) or 0.0)
        if analysis_mode == "advanced":
            sample_fps = settings.video_advanced_short_fps if dur <= 12.0 else (2.0 if dur <= 30.0 else 1.5)
            max_frames = 75
        else:
            sample_fps = settings.video_adaptive_short_fps if dur <= 10.0 else settings.video_sample_fps
            max_frames = max(1, min(60, int(settings.max_video_duration_seconds * sample_fps) + 1))

        frames = sample_video_frames(tmp_path, sample_fps=sample_fps, max_frames=max_frames)
        total = len(frames)

        frame_records: List[Dict[str, object]] = []
        ai_scores: List[float] = []
        df_scores: List[float] = []
        ai_latencies: List[float] = []
        df_latencies: List[float] = []
        faces_found_frames = 0
        rejected_face_count_total = 0
        ai_model_info = None
        df_model_info = None

        for idx, (ts, frame_img) in enumerate(frames):
            pct = 15 + int(((idx + 1) / max(total, 1)) * 68)
            session.progress = pct
            session.progress_stage = f"Analyzing frame {idx + 1} of {total} (t={ts:.1f}s)..."
            db.commit()

            ai_res, _, ai_ov = model_registry.predict_ai_generated(
                frame_img,
                with_heatmap=True,
                use_aspect_crops=settings.video_use_aspect_crops,
            )
            df_res, _, df_ov = model_registry.predict_facial_deepfake(frame_img, with_heatmap=True)
            ai_model_info = ai_res
            df_model_info = df_res
            rejected_face_count_total += int((df_res.get("result_data") or {}).get("rejected_faces", 0) or 0)

            category, ai_score, df_score = classify_frame_category(ai_res, df_res)
            if ai_score is not None:
                ai_scores.append(ai_score)
            if ai_res.get("inference_duration_ms") is not None:
                ai_latencies.append(float(ai_res["inference_duration_ms"]))
            if df_score is not None:
                df_scores.append(df_score)
                faces_found_frames += 1
            if df_res.get("inference_duration_ms") is not None and df_res.get("status") == "completed":
                df_latencies.append(float(df_res["inference_duration_ms"]))

            frame_key = f"{workspace_id}/{analysis_id}/frames/f_{idx:03d}.jpg"
            storage_service.save_bytes(frame_key, encode_thumbnail_jpeg(frame_img))

            hm_key = None
            chosen_ov = df_ov if (category == "facial_manipulation" and df_ov) else ai_ov
            if chosen_ov and (category in ("ai_generated", "facial_manipulation", "inconclusive") or idx == 0):
                hm_key = f"{workspace_id}/{analysis_id}/frames/hm_{idx:03d}.png"
                storage_service.save_bytes(hm_key, chosen_ov)

            frame_records.append(
                {
                    "index": idx,
                    "timestamp_s": ts,
                    "category": category,
                    "ai_score": ai_score,
                    "df_score": df_score,
                    "frame_key": frame_key,
                    "heatmap_key": hm_key,
                }
            )

        # --- Secondary Temporal Facial Verification (prevents isolated 1-frame false alarms!) ---
        neighbor_verifications: List[Dict[str, object]] = []
        df_flagged_indices = [i for i, fr in enumerate(frame_records) if fr["category"] == "facial_manipulation"]
        if settings.video_require_corroborated_face and len(df_flagged_indices) == 1:
            fi = df_flagged_indices[0]
            target_ts = float(frame_records[fi]["timestamp_s"])
            session.progress = 85
            session.progress_stage = f"Running neighboring-frame verification around t={target_ts:.2f}s..."
            db.commit()
            neighbor_hits = 0
            neighbor_tested = 0
            for off in (-0.5, -0.25, 0.25, 0.5):
                nts = max(0.0, min(max(dur - 0.05, 0.0), target_ts + off))
                if abs(nts - target_ts) < 0.12:
                    continue
                n_img = extract_frame_at_timestamp(tmp_path, nts, max_side=1280)
                if n_img is None:
                    continue
                n_df, _, _ = model_registry.predict_facial_deepfake(n_img, with_heatmap=False)
                n_sc = float((n_df.get("result_data") or {}).get("fake_probability", 0.0)) if n_df.get("status") == "completed" else None
                neighbor_tested += 1
                is_hit = n_sc is not None and n_sc >= settings.deepfake_threshold
                if is_hit:
                    neighbor_hits += 1
                neighbor_verifications.append({
                    "timestamp_s": round(nts, 2),
                    "status": n_df.get("status"),
                    "prediction": n_df.get("prediction"),
                    "df_score": round(n_sc, 4) if n_sc is not None else None,
                    "corroborates": is_hit,
                })
            if neighbor_hits == 0:
                frame_records[fi]["category"] = "inconclusive"
                logger.info(
                    "Downgraded isolated single-frame facial flag at t=%.2fs in %s (0/%d neighbor hits).",
                    target_ts, analysis_id[:8], neighbor_tested,
                )

        session.progress = 90
        session.progress_stage = "Aggregating suspicious intervals..."
        db.commit()

        step_s = 1.0 / max(0.1, sample_fps)
        duration_s = float(vmeta.get("duration_s", total * step_s))
        scene_boundaries = detect_scene_boundaries(frames, threshold=settings.video_scene_change_threshold)
        segments = aggregate_segments(frame_records, duration_s=duration_s, step_s=step_s)

        suspicious_duration = 0.0
        inconclusive_duration = 0.0
        no_anomaly_duration = 0.0
        not_analyzed_duration = 0.0
        has_ai = False
        has_df = False
        has_inc = False
        for seg in segments:
            seg_len = max(0.0, float(seg["end_time_s"]) - float(seg["start_time_s"]))
            cat = seg["category"]
            if cat in ("ai_generated", "facial_manipulation"):
                suspicious_duration += seg_len
            elif cat == "inconclusive":
                inconclusive_duration += seg_len
            elif cat == "no_anomaly":
                no_anomaly_duration += seg_len
            else:
                not_analyzed_duration += seg_len

            if cat == "ai_generated":
                has_ai = True
            elif cat == "facial_manipulation":
                has_df = True
            elif cat == "inconclusive":
                has_inc = True
            db.add(VideoSegment(analysis_id=session.id, **seg))

        flagged_frames = sum(1 for f in frame_records if f["category"] in ("ai_generated", "facial_manipulation"))
        inconclusive_frames = sum(1 for f in frame_records if f["category"] == "inconclusive")
        avg_ai = round(float(np.mean(ai_scores)), 4) if ai_scores else None
        peak_ai = round(float(max(ai_scores)), 4) if ai_scores else None

        # Store aggregated model results
        if ai_model_info:
            db.add(
                AnalysisResult(
                    analysis_id=session.id,
                    task="ai_generated",
                    model_name=ai_model_info["model_name"],
                    model_version=ai_model_info["model_version"],
                    status="completed" if ai_scores else ai_model_info["status"],
                    prediction=(
                        "potential_ai_generated"
                        if has_ai
                        else ("inconclusive" if any(f["category"] == "inconclusive" for f in frame_records) else "no_anomaly_detected")
                    ) if ai_scores else None,
                    confidence=round(float(max(ai_scores)), 4) if ai_scores else None,
                    threshold=ai_model_info["threshold"],
                    inference_duration_ms=round(float(np.mean(ai_latencies)), 2) if ai_latencies else None,
                    result_data={
                        "model_id": ai_model_info["result_data"].get("model_id"),
                        "frames_analyzed": len(ai_scores),
                        "mean_fake_probability": round(float(np.mean(ai_scores)), 4) if ai_scores else None,
                        "max_fake_probability": round(float(np.max(ai_scores)), 4) if ai_scores else None,
                    },
                )
            )
        if df_model_info:
            db.add(
                AnalysisResult(
                    analysis_id=session.id,
                    task="facial_deepfake",
                    model_name=df_model_info["model_name"],
                    model_version=df_model_info["model_version"],
                    status="completed" if df_scores else "not_applicable",
                    prediction=(
                        "potential_facial_manipulation"
                        if has_df
                        else "no_anomaly_detected"
                    ) if df_scores else "not_applicable",
                    confidence=round(float(max(df_scores)), 4) if df_scores else None,
                    threshold=df_model_info["threshold"],
                    inference_duration_ms=round(float(np.mean(df_latencies)), 2) if df_latencies else None,
                    result_data={
                        "model_id": df_model_info["result_data"].get("model_id"),
                        "frames_with_faces": faces_found_frames,
                        "mean_fake_probability": round(float(np.mean(df_scores)), 4) if df_scores else None,
                        "max_fake_probability": round(float(np.max(df_scores)), 4) if df_scores else None,
                    },
                )
            )

        if has_ai and has_df:
            verdict = "potential_ai_and_face_manipulation"
            headline = "Potential AI-Generated & Facial Manipulation Intervals Detected"
        elif has_df:
            verdict = "potential_facial_manipulation"
            headline = "Potential Facial Manipulation Intervals Detected"
        elif has_ai:
            verdict = "potential_ai_generated"
            headline = "Potential AI-Generated Intervals Detected"
        elif has_inc:
            verdict = "inconclusive"
            headline = "Inconclusive — Borderline Frame Scores Detected"
        elif not ai_scores and not df_scores:
            session.status = "failed"
            session.progress = 0
            session.progress_stage = "Model inference unavailable"
            session.error_message = "No ML models were available to analyze video frames."
            db.commit()
            return
        else:
            verdict = "no_detected_anomaly"
            headline = "No Strong Anomaly Detected in Sampled Frames"

        peak_score = max(
            [max(ai_scores) if ai_scores else 0.0, max(df_scores) if df_scores else 0.0]
        )

        # --- Embedded Audio Analysis (reuses AudioDNA pipeline independently) ---
        embedded_audio: Dict[str, Any] = {
            "status": "disabled_by_user",
            "has_audio": None,
            "reason": "Embedded audio analysis was turned off for this run (visual-only mode).",
            "segments": [],
        }
        sync_dna: Dict[str, Any] = {
            "status": "unavailable",
            "reason": (
                "No validated lip-sync model (e.g., SyncNet) is installed for CPU deployment. "
                "Synchronization scores are never fabricated."
            ),
        }
        audio_flagged = False
        audio_avg_score: Optional[float] = None
        audio_flagged_dur = 0.0
        audio_inc_dur = 0.0
        audio_no_anom_dur = 0.0

        if analyze_audio and settings.audio_enabled:
            session.progress = 92
            session.progress_stage = "Inspecting & analyzing embedded audio track (AudioDNA)..."
            db.commit()
            tmp_audio_wav = Path(settings.tmp_dir) / f"{analysis_id}_embedded.wav"
            try:
                probe = probe_and_extract_audio(tmp_path, tmp_audio_wav)
                if probe.get("status") != "extracted":
                    embedded_audio = {**probe, "segments": []}
                else:
                    from app.audio.pipeline import (
                        analyze_speech_activity,
                        decode_audio_to_16k_mono,
                        predict_audio_segments,
                        render_spectrogram_png,
                        render_waveform_png,
                    )
                    wav, ameta = decode_audio_to_16k_mono(tmp_audio_wav)
                    vad = analyze_speech_activity(wav, sr=ameta["analysis_sample_rate"])

                    wf_bytes = render_waveform_png(wav)
                    k_wf = f"{workspace_id}/{analysis_id}/audio_waveform.png"
                    storage_service.save_bytes(k_wf, wf_bytes)
                    db.add(
                        ForensicEvidence(
                            analysis_id=session.id,
                            evidence_type="audio_waveform",
                            label="Embedded Audio Waveform (16 kHz mono)",
                            measurements={"duration_s": ameta["duration_s"], "rms": vad["rms"], "peak": vad["peak"]},
                            visualization_key=k_wf,
                            explanation="Time-domain waveform of the default extracted audio stream (supporting context only).",
                        )
                    )

                    sp_bytes = render_spectrogram_png(wav, sr=ameta["analysis_sample_rate"])
                    k_sp = f"{workspace_id}/{analysis_id}/audio_spectrogram.png"
                    storage_service.save_bytes(k_sp, sp_bytes)
                    db.add(
                        ForensicEvidence(
                            analysis_id=session.id,
                            evidence_type="audio_spectrogram",
                            label="Embedded Audio STFT Spectrogram",
                            measurements={"sample_rate": ameta["analysis_sample_rate"], "spectral_flatness": vad["spectral_flatness"]},
                            visualization_key=k_sp,
                            explanation="Log-magnitude STFT spectrogram of the default extracted audio stream (supporting context only).",
                        )
                    )

                    if not vad["has_sufficient_speech"]:
                        db.add(
                            AnalysisResult(
                                analysis_id=session.id,
                                task="audio_deepfake",
                                model_name="Wav2Vec2-Large XLS-R Audio Deepfake Detector",
                                model_version=settings.audio_model_version,
                                status="not_applicable",
                                prediction="insufficient_speech",
                                confidence=None,
                                threshold=settings.audio_threshold,
                                inference_duration_ms=None,
                                result_data={"model_id": settings.audio_model_id, "speech_activity": vad},
                            )
                        )
                        embedded_audio = {
                            **probe,
                            "status": "insufficient_speech",
                            "duration_s": ameta["duration_s"],
                            "speech_activity": vad,
                            "reason": vad["reason"],
                            "segments": [
                                {
                                    "start_time_s": 0.0,
                                    "end_time_s": round(ameta["duration_s"], 2),
                                    "category": "not_analyzed",
                                    "max_score": None,
                                    "notes": vad["reason"],
                                }
                            ],
                        }
                    else:
                        a_res, a_segs = predict_audio_segments(
                            wav, sr=ameta["analysis_sample_rate"], analysis_mode=analysis_mode
                        )
                        db.add(AnalysisResult(analysis_id=session.id, **a_res))
                        if a_res["status"] == "unavailable":
                            embedded_audio = {
                                **probe,
                                "status": "unavailable",
                                "duration_s": ameta["duration_s"],
                                "reason": a_res["result_data"].get("error") or "Audio detector unavailable.",
                                "segments": [],
                            }
                        else:
                            audio_avg_score = a_res["result_data"].get("mean_fake_probability")
                            audio_peak_score = a_res["result_data"].get("max_fake_probability")
                            for sg in a_segs:
                                ln = max(0.0, float(sg["end_time_s"]) - float(sg["start_time_s"]))
                                if sg["category"] == "ai_generated":
                                    audio_flagged_dur += ln
                                elif sg["category"] == "inconclusive":
                                    audio_inc_dur += ln
                                elif sg["category"] == "no_anomaly":
                                    audio_no_anom_dur += ln
                            audio_flagged = a_res.get("prediction") == "potential_ai_generated"
                            embedded_audio = {
                                **probe,
                                "status": "completed",
                                "duration_s": ameta["duration_s"],
                                "prediction": a_res.get("prediction"),
                                "avg_audio_score": audio_avg_score,
                                "peak_audio_score": audio_peak_score,
                                "threshold": settings.audio_threshold,
                                "flagged_duration_s": round(audio_flagged_dur, 2),
                                "inconclusive_duration_s": round(audio_inc_dur, 2),
                                "no_anomaly_duration_s": round(audio_no_anom_dur, 2),
                                "speech_activity": vad,
                                "audio_domain": a_res["result_data"].get("audio_domain"),
                                "domain_warning": a_res["result_data"].get("domain_warning"),
                                "analysis_mode": analysis_mode,
                                "segments": a_segs,
                            }
            except Exception as aexc:
                logger.warning("Embedded audio analysis failed for %s (preserving visual result): %s", analysis_id, aexc)
                embedded_audio = {
                    "has_audio": True,
                    "status": "error",
                    "reason": f"Embedded audio analysis failed; visual results preserved. ({aexc})",
                    "segments": [],
                }
            finally:
                tmp_audio_wav.unlink(missing_ok=True)

        # Keep visual verdict independent of audio; annotate combined headline clearly
        if audio_flagged and not has_ai and not has_df:
            headline = "No Visual Anomaly · Potential Synthetic Audio Detected"
        elif audio_flagged and (has_ai or has_df):
            headline = f"{headline} + Potential Synthetic Audio"

        # Save compact per-frame timeline series for UI inspection
        timeline_series = [
            {
                "t": f["timestamp_s"],
                "category": f["category"],
                "ai_score": round(float(f["ai_score"]), 4) if f["ai_score"] is not None else None,
                "df_score": round(float(f["df_score"]), 4) if f["df_score"] is not None else None,
            }
            for f in frame_records
        ]

        prev_sha = (session.metadata_json or {}).get("sha256")
        session.metadata_json = {
            **vmeta,
            **({"sha256": prev_sha} if prev_sha else {}),
            "sample_fps": sample_fps,
            "analysis_mode": analysis_mode,
            "video_dna_version": settings.video_dna_version,
            "decision_engine_version": settings.decision_engine_version,
            "preprocessing_version": settings.preprocessing_version,
            "aspect_crops_enabled": settings.video_use_aspect_crops,
            "analyze_audio_requested": bool(analyze_audio),
            "analyzed_frames": total,
            "flagged_frames": flagged_frames,
            "inconclusive_frames": inconclusive_frames,
            "frames_with_faces": faces_found_frames,
            "rejected_face_candidates": rejected_face_count_total,
            "neighbor_face_verifications": neighbor_verifications,
            "scene_count": len(scene_boundaries),
            "scene_boundaries_s": scene_boundaries,
            "suspicious_duration_s": round(min(duration_s, suspicious_duration), 2),
            "inconclusive_duration_s": round(min(duration_s, inconclusive_duration), 2),
            "no_anomaly_duration_s": round(min(duration_s, no_anomaly_duration), 2),
            "not_analyzed_duration_s": round(min(duration_s, not_analyzed_duration), 2),
            "avg_ai_score": avg_ai,
            "peak_ai_score": peak_ai,
            "timeline_series": timeline_series,
            "embedded_audio": embedded_audio,
            "sync_dna": sync_dna,
        }
        session.summary_verdict = verdict
        session.summary_confidence = round(float(peak_score), 4)
        session.explanation_json = {
            "verdict": verdict,
            "headline": headline,
            "what": [
                f"Analyzed {total} sampled frame(s) across {duration_s:.1f}s ({len(scene_boundaries)} detected scene(s)) at {sample_fps:.1f} fps.",
                f"Visual timeline: {flagged_frames}/{total} sampled frame(s) flagged ({suspicious_duration:.1f}s est. flagged, {inconclusive_duration:.1f}s inconclusive, {no_anomaly_duration:.1f}s no anomaly detected).",
                f"Faces detected in {faces_found_frames} of {total} sampled frame(s) (frontal + side-profile detection).",
                (
                    f"Embedded audio (AudioDNA): {embedded_audio.get('prediction', 'completed').replace('_', ' ')} — mean synthetic speech score {audio_avg_score * 100:.1f}% ({audio_flagged_dur:.1f}s flagged)."
                    if embedded_audio.get("status") == "completed" and audio_avg_score is not None
                    else f"Embedded audio (AudioDNA): {str(embedded_audio.get('status', 'skipped')).replace('_', ' ')} — {embedded_audio.get('reason', '')}"
                ),
            ],
            "why": [
                f"Synthetic detector ({ai_model_info['model_name'] if ai_model_info else 'AI detector'}) — peak frame score: {max(ai_scores) * 100:.1f}%, average: {np.mean(ai_scores) * 100:.1f}%." if ai_scores else "AI-generated detector did not produce frame scores.",
                f"Facial deepfake detector (EfficientNet-B4) — peak frame score: {max(df_scores) * 100:.1f}%." if df_scores else "No usable human faces were detected in sampled frames.",
                "AudioDNA and VideoDNA scores are evaluated independently — a synthetic audio flag never inflates visual scores.",
            ],
            "where": "Use the aligned Visual and Audio timelines below to seek the video player directly to any flagged timestamp.",
            "limitations": [
                "Visual analysis uses frame-level image classifiers (not a dedicated temporal video deepfake model).",
                "Timestamp localization is approximate and depends on sampling rate / 4s audio windows. Unsampled intermediate frames were NOT analyzed.",
                "Detector scores are statistical indicators — they do NOT represent the percentage of the video conclusively generated by AI.",
                "SyncDNA (lip-sync verification) is currently unavailable on CPU; no synchronization score is produced.",
            ],
            "confidence_note": "Peak and interval scores represent raw synthetic detector outputs across sampled frames and do not guarantee authenticity.",
            "summary_score": round(float(peak_score), 4),
        }
        session.status = "completed"
        session.progress = 100
        session.progress_stage = "Completed"
        session.updated_at = datetime.now(timezone.utc)
        db.commit()

    except Exception as exc:
        logger.exception("Video job failed for %s: %s", analysis_id, exc)
        session = db.get(AnalysisSession, analysis_id)
        if session:
            session.status = "failed"
            session.progress = 0
            session.progress_stage = "Failed"
            session.error_message = str(exc)
            db.commit()
    finally:
        db.close()
        tmp_path.unlink(missing_ok=True)
        if acquired:
            _VIDEO_SEMAPHORE.release()


def reanalyze_session(
    db: Session,
    workspace_id: str,
    source_session: AnalysisSession,
    analysis_mode: str = "standard",
) -> AnalysisSession:
    """
    Re-run the latest active detection pipeline on a saved session's original uploaded
    media without overwriting or deleting the previous revision.
    """
    if not source_session.media_storage_key:
        raise FileNotFoundError(
            "Original media file reference is missing for this saved analysis. Please upload the file again."
        )
    media_path = storage_service.get_path(source_session.media_storage_key)
    if not media_path or not media_path.exists():
        raise FileNotFoundError(
            "Original uploaded media file is unavailable in storage. Please upload the file again to analyze."
        )

    root_id = source_session.root_analysis_id or source_session.id
    # Prevent duplicate concurrent re-analysis requests on the same revision lineage
    in_flight = (
        db.query(AnalysisSession)
        .filter(
            AnalysisSession.workspace_id == workspace_id,
            AnalysisSession.root_analysis_id == root_id,
            AnalysisSession.status.in_(("pending", "processing")),
        )
        .first()
    )
    if in_flight:
        raise RuntimeError(
            f"A revision ({in_flight.title}) is already {in_flight.status}. Wait for it to complete before re-analyzing."
        )

    revisions = (
        db.query(AnalysisSession)
        .filter(
            AnalysisSession.workspace_id == workspace_id,
            AnalysisSession.root_analysis_id == root_id,
        )
        .order_by(AnalysisSession.revision_number.asc(), AnalysisSession.created_at.asc())
        .all()
    )
    next_rev = max((r.revision_number or 1 for r in revisions), default=1) + 1
    root_title = revisions[0].title if revisions else source_session.title
    raw_bytes = media_path.read_bytes()

    if source_session.media_type == "image":
        return run_image_analysis(
            db=db,
            workspace_id=workspace_id,
            original_filename=source_session.original_filename,
            content_type=source_session.media_mime_type or "image/png",
            raw_bytes=raw_bytes,
            parent_analysis_id=source_session.id,
            root_analysis_id=root_id,
            revision_number=next_rev,
            root_title=root_title,
            analysis_mode=analysis_mode,
        )
    elif source_session.media_type == "video":
        return enqueue_video_analysis(
            db=db,
            workspace_id=workspace_id,
            original_filename=source_session.original_filename,
            content_type=source_session.media_mime_type or "video/mp4",
            raw_bytes=raw_bytes,
            parent_analysis_id=source_session.id,
            root_analysis_id=root_id,
            revision_number=next_rev,
            root_title=root_title,
            analysis_mode=analysis_mode,
        )
    elif source_session.media_type == "audio":
        return run_audio_analysis(
            db=db,
            workspace_id=workspace_id,
            original_filename=source_session.original_filename,
            content_type=source_session.media_mime_type or "audio/wav",
            raw_bytes=raw_bytes,
            parent_analysis_id=source_session.id,
            root_analysis_id=root_id,
            revision_number=next_rev,
            root_title=root_title,
            analysis_mode=analysis_mode,
        )
    else:
        raise ValueError(f"Re-analysis is not yet available for media type '{source_session.media_type}'.")


def run_audio_analysis(
    db: Session,
    workspace_id: str,
    original_filename: str,
    content_type: str,
    raw_bytes: bytes,
    custom_title: Optional[str] = None,
    parent_analysis_id: Optional[str] = None,
    root_analysis_id: Optional[str] = None,
    revision_number: int = 1,
    root_title: Optional[str] = None,
    analysis_mode: str = "standard",
) -> AnalysisSession:
    """Run genuine XLS-R audio deepfake detection + domain check + waveform/spectrogram."""
    mode = "advanced" if (analysis_mode or "").lower() == "advanced" else "standard"
    from app.audio.pipeline import (
        analyze_speech_activity,
        decode_audio_to_16k_mono,
        predict_audio_segments,
        render_spectrogram_png,
        render_waveform_png,
    )

    settings = get_settings()
    safe_orig = sanitize_filename(original_filename)
    analysis_id = uuid.uuid4().hex
    storage_key = f"{workspace_id}/{analysis_id}/{generate_safe_storage_name(safe_orig)}"

    title = _resolve_upload_title(
        db=db,
        workspace_id=workspace_id,
        media_type="audio",
        safe_orig=safe_orig,
        custom_title=custom_title,
        fallback_label="Audio Analysis",
        root_analysis_id=root_analysis_id,
        revision_number=revision_number,
        root_title=root_title,
    )

    tmp_path = Path(settings.tmp_dir) / f"{analysis_id}_{generate_safe_storage_name(safe_orig)}"
    tmp_path.write_bytes(raw_bytes)
    try:
        wav, ameta = decode_audio_to_16k_mono(tmp_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    if ameta["duration_s"] > settings.max_audio_duration_seconds:
        tmp_path.unlink(missing_ok=True)
        raise ValueError(
            f"Audio duration ({ameta['duration_s']:.1f}s) exceeds the maximum allowed "
            f"{settings.max_audio_duration_seconds} seconds."
        )

    storage_service.save_file(storage_key, tmp_path)
    tmp_path.unlink(missing_ok=True)

    vad = analyze_speech_activity(wav, sr=ameta["analysis_sample_rate"])
    session = AnalysisSession(
        id=analysis_id,
        workspace_id=workspace_id,
        title=title,
        normalized_title=normalize_title(title),
        media_type="audio",
        original_filename=safe_orig,
        media_storage_key=storage_key,
        media_mime_type=content_type or f"audio/{ameta['format'].lower()}",
        file_size_bytes=len(raw_bytes),
        metadata_json={**ameta, "sha256": hashlib.sha256(raw_bytes).hexdigest(), "speech_activity": vad},
        parent_analysis_id=parent_analysis_id,
        root_analysis_id=root_analysis_id or analysis_id,
        revision_number=max(1, revision_number),
        status="processing",
        progress=25,
        progress_stage="Generating waveform & spectrogram…",
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    try:
        # Genuine audio visualizations (waveform & log-magnitude spectrogram)
        wf_bytes = render_waveform_png(wav)
        k_wf = f"{workspace_id}/{analysis_id}/audio_waveform.png"
        storage_service.save_bytes(k_wf, wf_bytes)
        db.add(
            ForensicEvidence(
                analysis_id=session.id,
                evidence_type="audio_waveform",
                label="Audio Waveform (Mono 16 kHz)",
                measurements={"duration_s": ameta["duration_s"], "rms": vad["rms"], "peak": vad["peak"]},
                visualization_key=k_wf,
                explanation=(
                    "Time-domain amplitude envelope of the decoded mono audio signal. "
                    "Visualized for inspection only; waveform shape alone does not prove synthetic speech."
                ),
            )
        )

        sp_bytes = render_spectrogram_png(wav, sr=ameta["analysis_sample_rate"])
        k_sp = f"{workspace_id}/{analysis_id}/audio_spectrogram.png"
        storage_service.save_bytes(k_sp, sp_bytes)
        db.add(
            ForensicEvidence(
                analysis_id=session.id,
                evidence_type="audio_spectrogram",
                label="Log-Magnitude STFT Spectrogram",
                measurements={"sample_rate": ameta["analysis_sample_rate"], "spectral_flatness": vad["spectral_flatness"]},
                visualization_key=k_sp,
                explanation=(
                    "Short-time Fourier transform log-magnitude frequency view across time. "
                    "Visualized as supporting forensic context only; not conclusive proof of voice cloning."
                ),
            )
        )

        if not vad["has_sufficient_speech"]:
            # Never classify silence, pure tones, or broadband noise as authentic speech
            db.add(
                AnalysisResult(
                    analysis_id=session.id,
                    task="audio_deepfake",
                    model_name="Wav2Vec2-Large XLS-R Audio Deepfake Detector",
                    model_version=settings.audio_model_version,
                    status="not_applicable",
                    prediction="insufficient_speech",
                    confidence=None,
                    threshold=settings.audio_threshold,
                    inference_duration_ms=None,
                    result_data={"model_id": settings.audio_model_id, "speech_activity": vad},
                )
            )
            db.add(
                VideoSegment(
                    analysis_id=session.id,
                    start_time_s=0.0,
                    end_time_s=round(ameta["duration_s"], 2),
                    category="not_analyzed",
                    frame_count=1,
                    avg_ai_score=None,
                    avg_deepfake_score=None,
                    max_score=None,
                    representative_timestamp_s=0.0,
                    notes=vad["reason"],
                )
            )
            session.summary_verdict = "insufficient_speech"
            session.summary_confidence = None
            session.explanation_json = {
                "verdict": "insufficient_speech",
                "headline": "Insufficient Speech or Unsupported Audio Content",
                "what": [vad["reason"], "Synthetic speech inference was skipped to avoid false classifications."],
                "why": [
                    f"Measured RMS energy: {vad['rms']:.5f}, active frames: {vad['active_frame_ratio'] * 100:.1f}%, spectral flatness: {vad['spectral_flatness']:.3f}.",
                ],
                "where": "Inspect the waveform and spectrogram below to confirm the recording contains clear speech.",
                "limitations": [
                    "Silence, music-only tracks, pure tones, and broadband noise cannot be classified as authentic or synthetic human speech.",
                ],
                "confidence_note": "No detector score was produced because speech activity checks did not pass.",
                "summary_score": None,
            }
            session.status = "completed"
            session.progress = 100
            session.progress_stage = "Completed"
            session.updated_at = datetime.now(timezone.utc)
            db.commit()
            db.refresh(session)
            return session

        # Run genuine XLS-R segmented inference with acoustic domain check
        audio_res, seg_records = predict_audio_segments(
            wav, sr=ameta["analysis_sample_rate"], analysis_mode=mode
        )
        db.add(AnalysisResult(analysis_id=session.id, **audio_res))
        if audio_res["status"] == "unavailable":
            session.status = "failed"
            session.progress = 0
            session.progress_stage = "Audio model unavailable"
            session.error_message = audio_res["result_data"].get("error") or "Audio detector could not be loaded."
            db.commit()
            db.refresh(session)
            return session

        susp_dur = 0.0
        inc_dur = 0.0
        no_anom_dur = 0.0
        for sr_row in seg_records:
            length = max(0.0, float(sr_row["end_time_s"]) - float(sr_row["start_time_s"]))
            if sr_row["category"] == "ai_generated":
                susp_dur += length
            elif sr_row["category"] == "inconclusive":
                inc_dur += length
            elif sr_row["category"] == "no_anomaly":
                no_anom_dur += length
            db.add(VideoSegment(analysis_id=session.id, **sr_row))

        pred = audio_res["prediction"]
        mean_sc = audio_res["result_data"].get("mean_fake_probability")
        peak_sc = audio_res["result_data"].get("max_fake_probability")
        if pred == "potential_ai_generated":
            verdict = "potential_ai_generated"
            headline = "Potential AI-Generated or Synthetic Speech Detected"
        elif pred == "inconclusive":
            verdict = "inconclusive"
            headline = "Inconclusive — Borderline Synthetic Speech Scores"
        elif pred == "insufficient_speech":
            verdict = "insufficient_speech"
            headline = "Insufficient Speech Detected"
        else:
            verdict = "no_detected_anomaly"
            headline = "No Strong Synthetic Speech Anomaly Detected"

        session.metadata_json = {
            **ameta,
            "analysis_mode": mode,
            "audio_dna_version": settings.audio_dna_version,
            "decision_engine_version": settings.decision_engine_version,
            "preprocessing_version": settings.preprocessing_version,
            "speech_activity": vad,
            "segments_analyzed": audio_res["result_data"].get("segments_analyzed", 0),
            "suspicious_duration_s": round(susp_dur, 2),
            "inconclusive_duration_s": round(inc_dur, 2),
            "no_anomaly_duration_s": round(no_anom_dur, 2),
            "avg_audio_score": mean_sc,
            "peak_audio_score": peak_sc,
        }
        session.summary_verdict = verdict
        session.summary_confidence = audio_res["confidence"]
        session.explanation_json = {
            "verdict": verdict,
            "headline": headline,
            "what": [
                f"Analyzed {audio_res['result_data'].get('segments_analyzed', 0)} active {settings.audio_segment_seconds:.0f}s speech segment(s) across {ameta['duration_s']:.1f}s ({ameta['format']}, decoded via {ameta['decoder']}).",
                f"Mean synthetic speech detector score: {mean_sc * 100:.1f}% (peak segment: {peak_sc * 100:.1f}%, threshold: {settings.audio_threshold:.2f})." if mean_sc is not None else "No active speech segments scored.",
            ],
            "why": [
                "Model: Gustking/wav2vec2-large-xlsr-deepfake-audio-classification (Apache-2.0, XLS-R 53 multilingual, verified id2label 0=real, 1=fake).",
                f"Active audio coverage: {vad['active_frame_ratio'] * 100:.1f}% active frames; est. flagged={susp_dur:.1f}s, inconclusive={inc_dur:.1f}s, low-anomaly={no_anom_dur:.1f}s.",
            ],
            "where": "Use the clickable segment timeline below to jump the audio player directly to any timestamp.",
            "limitations": [
                "Detector scores are statistical indicators — they do NOT conclusively prove speaker identity, authenticity, or the specific cloning platform used.",
                "Heavy background music, extreme compression, or non-English dialects (e.g., Telugu/Hindi) have NOT been independently benchmarked at scale and may yield higher error rates.",
                "Segment-level timestamps depend on 4-second non-overlapping analysis windows and are approximate.",
            ],
            "confidence_note": "Mean detector score is NOT the percentage of audio duration that is fake.",
            "summary_score": audio_res["confidence"],
        }
        session.status = "completed"
        session.progress = 100
        session.progress_stage = "Completed"
        session.updated_at = datetime.now(timezone.utc)
        db.commit()
        db.refresh(session)
        return session

    except Exception as exc:
        logger.exception("Audio analysis failed for %s: %s", analysis_id, exc)
        session.status = "failed"
        session.progress = 0
        session.progress_stage = "Failed"
        session.error_message = str(exc)
        db.commit()
        db.refresh(session)
        return session


def get_revision_history(
    db: Session,
    workspace_id: str,
    session: AnalysisSession,
) -> RevisionsResponseDTO:
    """Return all revisions sharing the same root_analysis_id plus a factual before/after diff."""
    root_id = session.root_analysis_id or session.id
    rows = (
        db.query(AnalysisSession)
        .filter(
            AnalysisSession.workspace_id == workspace_id,
            AnalysisSession.root_analysis_id == root_id,
        )
        .order_by(AnalysisSession.revision_number.asc(), AnalysisSession.created_at.asc())
        .all()
    )
    entries: List[RevisionEntryDTO] = []
    for r in rows:
        primary = next(
            (res for res in (r.results or []) if res.task in ("ai_generated", "audio_deepfake")),
            (r.results[0] if r.results else None),
        )
        scores_by_task: Dict[str, Optional[float]] = {}
        for res in r.results or []:
            rd = res.result_data if isinstance(res.result_data, dict) else {}
            sc = rd.get("fake_probability")
            if sc is None:
                sc = rd.get("max_fake_probability")
            if sc is None:
                sc = rd.get("synthetic_probability")
            scores_by_task[res.task] = float(sc) if isinstance(sc, (int, float)) else res.confidence
        entries.append(
            RevisionEntryDTO(
                id=r.id,
                title=r.title,
                parent_analysis_id=r.parent_analysis_id,
                root_analysis_id=r.root_analysis_id or r.id,
                revision_number=max(1, r.revision_number or 1),
                status=r.status,
                summary_verdict=r.summary_verdict,
                summary_confidence=r.summary_confidence,
                model_name=primary.model_name if primary else None,
                model_version=primary.model_version if primary else None,
                scores_by_task=scores_by_task,
                created_at=r.created_at,
            )
        )

    comparison = None
    completed = [e for e in entries if e.status == "completed"]
    if len(completed) >= 2:
        prev_e, latest_e = completed[-2], completed[-1]
        comparison = {
            "previous_id": prev_e.id,
            "previous_revision": prev_e.revision_number,
            "previous_model": prev_e.model_name,
            "previous_version": prev_e.model_version,
            "previous_verdict": prev_e.summary_verdict,
            "previous_score": prev_e.summary_confidence,
            "previous_scores_by_task": prev_e.scores_by_task,
            "latest_id": latest_e.id,
            "latest_revision": latest_e.revision_number,
            "latest_model": latest_e.model_name,
            "latest_version": latest_e.model_version,
            "latest_verdict": latest_e.summary_verdict,
            "latest_score": latest_e.summary_confidence,
            "latest_scores_by_task": latest_e.scores_by_task,
            "verdict_changed": prev_e.summary_verdict != latest_e.summary_verdict,
            "note": (
                "Differences reflect model version or pipeline updates. "
                "A higher or lower detector score does not by itself prove improved accuracy."
            ),
        }

    return RevisionsResponseDTO(
        root_analysis_id=root_id,
        current_analysis_id=session.id,
        revisions=entries,
        comparison=comparison,
    )
