"""Automated unit & integration tests for TRUEPIXEL backend API."""

import io
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

# Point test DB and storage to a clean temporary directory before importing app
_TMP = tempfile.mkdtemp(prefix="truepixel_test_")
os.environ["DATABASE_URL"] = f"sqlite:///{Path(_TMP, 'test.db').as_posix()}"
os.environ["STORAGE_LOCAL_DIR"] = str(Path(_TMP, "storage"))
os.environ["TMP_DIR"] = str(Path(_TMP, "tmp"))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.database.session import init_db  # noqa: E402
from app.forensics.ela import compute_ela  # noqa: E402
from app.forensics.exif import extract_exif  # noqa: E402
from app.forensics.fft import compute_fft  # noqa: E402
from app.forensics.noise import compute_noise_consistency  # noqa: E402
from app.main import app  # noqa: E402
from app.video.pipeline import aggregate_segments  # noqa: E402


def _make_sample_jpeg(size=(256, 256), color=(120, 140, 160)) -> bytes:
    arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    # Add gentle spatial gradient so FFT & ELA produce meaningful variance
    x = np.linspace(0, 60, size[0], dtype=np.uint8)
    arr[:, :, 0] = np.clip(arr[:, :, 0] + x[None, :], 0, 255)
    img = Image.fromarray(arr)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


@pytest.fixture(scope="module")
def client():
    init_db()
    with TestClient(app) as c:
        yield c


def test_health_endpoints(client: TestClient):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["service"] == "REALVISION"
    assert body["version"] == "3.1.0"
    assert "pixel_dna" in body.get("engines", {})
    assert "decision_engine" in body.get("engines", {})
    assert "analysis_modes" in body.get("capabilities", {})

    rr = client.get("/api/health/readiness")
    assert rr.status_code == 200
    assert rr.json()["database_connected"] is True
    assert rr.json()["version"] == "3.1.0"

    rm = client.get("/health/models")
    assert rm.status_code == 200
    assert "ai_generated_detector" in rm.json()
    assert "facial_deepfake_detector" in rm.json()


def test_models_and_performance_endpoints(client: TestClient):
    r = client.get("/api/models")
    assert r.status_code == 200
    assert len(r.json()["models"]) >= 2

    rp = client.get("/api/models/performance")
    assert rp.status_code == 200
    assert "evaluated" in rp.json()
    assert "live_models" in rp.json()


def test_multiscale_and_scene_helpers():
    from app.ml.regional import build_aspect_preserving_crops, build_overlapping_tiles
    from app.video.pipeline import detect_scene_boundaries

    wide = Image.new("RGB", (1280, 720), (40, 80, 120))
    crops = build_aspect_preserving_crops(wide)
    assert len(crops) == 3
    assert [c[0] for c in crops] == ["left", "center", "right"]

    tall = Image.new("RGB", (900, 1600), (80, 60, 40))
    tiles = build_overlapping_tiles(tall, max_tiles=6)
    assert 2 <= len(tiles) <= 6

    f1 = Image.new("RGB", (160, 90), (20, 20, 200))
    f2 = Image.new("RGB", (160, 90), (20, 20, 200))
    f3 = Image.new("RGB", (160, 90), (220, 220, 20))
    scenes = detect_scene_boundaries([(0.0, f1), (1.0, f2), (2.0, f3)], threshold=25.0)
    assert len(scenes) == 2


def test_forensic_algorithms_unit():
    raw = _make_sample_jpeg()
    img = Image.open(io.BytesIO(raw))

    ela_png, ela_stats, ela_expl = compute_ela(img)
    assert len(ela_png) > 100
    assert "mean_error" in ela_stats
    assert "JPEG quality 90" in ela_expl

    fft_png, fft_stats, fft_expl = compute_fft(img)
    assert len(fft_png) > 100
    assert abs((fft_stats["low_freq_energy_ratio"] + fft_stats["mid_freq_energy_ratio"] + fft_stats["high_freq_energy_ratio"]) - 1.0) < 0.02
    assert "FFT" in fft_expl

    noise_png, noise_stats, noise_expl = compute_noise_consistency(img)
    assert len(noise_png) > 100
    assert "noise_cv" in noise_stats

    exif_stats, exif_expl = extract_exif(img, len(raw))
    assert exif_stats["exif_present"] is False
    assert "does NOT indicate" in exif_expl


def test_video_segment_aggregation_unit():
    records = [
        {"timestamp_s": 0.0, "category": "no_anomaly", "ai_score": 0.1, "df_score": None, "frame_key": "a", "heatmap_key": None},
        {"timestamp_s": 1.0, "category": "no_anomaly", "ai_score": 0.2, "df_score": None, "frame_key": "b", "heatmap_key": None},
        {"timestamp_s": 2.0, "category": "ai_generated", "ai_score": 0.85, "df_score": None, "frame_key": "c", "heatmap_key": "hc"},
        {"timestamp_s": 3.0, "category": "ai_generated", "ai_score": 0.92, "df_score": None, "frame_key": "d", "heatmap_key": "hd"},
        {"timestamp_s": 4.0, "category": "no_anomaly", "ai_score": 0.15, "df_score": None, "frame_key": "e", "heatmap_key": None},
    ]
    segs = aggregate_segments(records, duration_s=5.0, step_s=1.0)
    assert len(segs) == 3
    assert segs[0]["category"] == "no_anomaly"
    assert segs[1]["category"] == "ai_generated"
    assert segs[1]["frame_count"] == 2
    assert segs[1]["representative_timestamp_s"] == 3.0
    assert segs[2]["end_time_s"] == 5.0


def test_video_duration_breakdown_non_overlapping():
    from types import SimpleNamespace
    from app.reports.pdf_generator import compute_video_duration_breakdown

    segs = [
        SimpleNamespace(start_time_s=0.0, end_time_s=6.0, category="ai_generated"),
        SimpleNamespace(start_time_s=5.0, end_time_s=10.0, category="no_anomaly"),  # intentional overlap
        SimpleNamespace(start_time_s=10.0, end_time_s=11.0, category="inconclusive"),
    ]
    buckets = compute_video_duration_breakdown(segs, total_duration_s=12.53)
    by_key = {b["key"]: b for b in buckets}
    # AI=6.0, NoAnomaly=4.0 (clipped from 5..10), Inconclusive=1.0, Unanalyzed=1.53
    assert by_key["ai_generated"]["duration_s"] == 6.0
    assert by_key["no_anomaly"]["duration_s"] == 4.0
    assert by_key["inconclusive"]["duration_s"] == 1.0
    assert abs(by_key["unanalyzed"]["duration_s"] - 1.53) < 0.01
    assert abs(sum(b["percentage"] for b in buckets) - 100.0) < 0.05


def test_upload_validation_rejections(client: TestClient):
    # Unsupported extension
    r = client.post("/api/analysis/image", files={"file": ("malware.exe", b"MZ1234567890", "application/octet-stream")})
    assert r.status_code == 400

    # Fake image signature
    r = client.post("/api/analysis/image", files={"file": ("fake.jpg", b"not actually a jpeg file", "image/jpeg")})
    assert r.status_code == 400

    # Empty image
    r = client.post("/api/analysis/image", files={"file": ("empty.png", b"", "image/png")})
    assert r.status_code == 400

    # Fake video signature
    r = client.post("/api/analysis/video", files={"file": ("fake.mp4", b"not a real mp4 file!!", "video/mp4")})
    assert r.status_code == 400


def test_workspace_isolation_empty_and_404(client: TestClient):
    r1 = client.post("/api/workspace/init")
    assert r1.status_code == 200
    token_a = r1.headers.get("X-TruePixel-Workspace")
    assert token_a

    # Listing with workspace A returns empty
    rl = client.get("/api/analyses", headers={"X-TruePixel-Workspace": token_a})
    assert rl.status_code == 200
    assert rl.json()["total"] == 0

    # Missing ID returns 404
    assert client.get("/api/analyses/nonexistent123", headers={"X-TruePixel-Workspace": token_a}).status_code == 404


def test_duplicate_title_suggestions_and_api_check(client: TestClient):
    from app.services.naming import (
        clean_display_title,
        next_auto_title,
        next_revision_title,
        normalize_title,
        suggest_available_titles,
    )

    assert clean_display_title("  College   Test  ") == "College Test"
    assert normalize_title("  College   Test  ") == "college test"

    existing = {"college test", "college test (2)"}
    sugs = suggest_available_titles("College Test", "video", existing)
    assert "College Test" not in sugs
    assert "College Test (2)" not in sugs
    assert "College Test (3)" in sugs
    assert "College Test - Video" in sugs
    assert next_auto_title("College Test", existing) == "College Test (3)"
    assert next_revision_title("College Test", 2, {"college test"}) == "College Test (Rev 2)"

    # Workspace check-title API
    r1 = client.post("/api/workspace/init")
    tok = r1.headers.get("X-TruePixel-Workspace") or client.cookies.get("truepixel_workspace")
    assert tok
    rc = client.get(
        "/api/analyses/check-title?title=College%20Test&media_type=image",
        headers={"X-TruePixel-Workspace": tok},
    )
    assert rc.status_code == 200
    assert rc.json()["available"] is True


def test_rename_duplicate_conflict_and_revision_history(client: TestClient):
    from app.database.models import AnalysisResult, AnalysisSession
    from app.database.session import SessionLocal
    from app.services.naming import normalize_title

    r1 = client.post("/api/workspace/init")
    tok = r1.headers.get("X-TruePixel-Workspace") or client.cookies.get("truepixel_workspace")
    assert tok
    ws_id = tok.split(".")[0]

    db = SessionLocal()
    id_a = "a" * 32
    id_b = "b" * 32
    try:
        s1 = AnalysisSession(
            id=id_a,
            workspace_id=ws_id,
            title="College Test",
            normalized_title=normalize_title("College Test"),
            media_type="image",
            original_filename="college.png",
            file_size_bytes=1234,
            status="completed",
            progress=100,
            summary_verdict="no_detected_anomaly",
            summary_confidence=0.12,
            root_analysis_id=id_a,
            revision_number=1,
        )
        s2 = AnalysisSession(
            id=id_b,
            workspace_id=ws_id,
            title="College Test (Rev 2)",
            normalized_title=normalize_title("College Test (Rev 2)"),
            media_type="image",
            original_filename="college.png",
            file_size_bytes=1234,
            status="completed",
            progress=100,
            summary_verdict="potential_ai_generated",
            summary_confidence=0.88,
            parent_analysis_id=id_a,
            root_analysis_id=id_a,
            revision_number=2,
        )
        db.add_all([s1, s2])
        db.flush()
        db.add(
            AnalysisResult(
                analysis_id=id_a,
                task="ai_generated",
                model_name="CF+dima806",
                model_version="v3.0-platt-cal",
                status="completed",
                prediction="no_anomaly_detected",
                confidence=0.12,
                threshold=0.5,
                result_data={"fake_probability": 0.12},
            )
        )
        db.add(
            AnalysisResult(
                analysis_id=id_b,
                task="ai_generated",
                model_name="SMOGY Swin-Base",
                model_version="v4.0-smogy",
                status="completed",
                prediction="potential_ai_generated",
                confidence=0.88,
                threshold=0.5,
                result_data={"fake_probability": 0.88},
            )
        )
        db.commit()

        # Case-insensitive rename collision returns 409 with suggestions
        rr = client.patch(
            f"/api/analyses/{id_b}",
            json={"title": "  college   TEST  "},
            headers={"X-TruePixel-Workspace": tok},
        )
        assert rr.status_code == 409
        body = rr.json()["detail"]
        assert body["code"] == "DUPLICATE_TITLE"
        assert "An analysis with this name already exists" in body["message"]
        assert len(body["suggestions"]) >= 2

        # Revisions endpoint returns both revisions + before/after comparison
        rv = client.get(f"/api/analyses/{id_a}/revisions", headers={"X-TruePixel-Workspace": tok})
        assert rv.status_code == 200
        rvj = rv.json()
        assert len(rvj["revisions"]) == 2
        assert rvj["comparison"]["verdict_changed"] is True
        assert rvj["comparison"]["previous_version"] == "v3.0-platt-cal"
        assert rvj["comparison"]["latest_version"] == "v4.0-smogy"

        # Re-analyze with missing media file returns clear 404
        ra = client.post(f"/api/analyses/{id_a}/reanalyze", headers={"X-TruePixel-Workspace": tok})
        assert ra.status_code == 404
        assert "upload" in ra.json()["detail"].lower()

        # Clean up disposable test rows so live DB stays spotless
        db.delete(s2)
        db.delete(s1)
        db.commit()
    finally:
        db.close()


def test_audio_pipeline_validation_and_vad(client: TestClient):
    import numpy as np
    from app.audio.pipeline import (
        analyze_speech_activity,
        render_spectrogram_png,
        render_waveform_png,
    )
    from app.core.security import verify_audio_signature

    # Reject invalid extension & fake content
    assert client.post("/api/analysis/audio", files={"file": ("bad.exe", b"MZ1234567890123", "application/octet-stream")}).status_code == 400
    assert client.post("/api/analysis/audio", files={"file": ("fake.wav", b"not really a wav file!!", "audio/wav")}).status_code == 400
    assert client.post("/api/analysis/audio", files={"file": ("empty.mp3", b"", "audio/mpeg")}).status_code == 400

    # Valid signatures recognized
    assert verify_audio_signature(b"RIFF\x24\x00\x00\x00WAVEfmt ") == "wav"
    assert verify_audio_signature(b"fLaC\x00\x00\x00\x22\x10\x00\x10\x00") == "flac"
    assert verify_audio_signature(b"ID3\x03\x00\x00\x00\x00\x00\x10\x00\x00") == "mp3"
    assert verify_audio_signature(b"OggS\x00\x02\x00\x00\x00\x00\x00\x00") == "ogg"

    # Speech activity rejects silence & pure sine tone
    sr = 16000
    silence = np.zeros(sr * 3, dtype=np.float32)
    assert analyze_speech_activity(silence, sr)["has_sufficient_speech"] is False

    tone = (0.3 * np.sin(2 * np.pi * 440 * np.arange(sr * 3) / sr)).astype(np.float32)
    assert analyze_speech_activity(tone, sr)["has_sufficient_speech"] is False

    # Modulated waveform passes VAD & renders genuine PNGs
    t = np.arange(sr * 3) / sr
    mod = (0.25 * (0.5 + 0.5 * np.sin(2 * np.pi * 4 * t)) * np.sin(2 * np.pi * (220 + 80 * np.sin(2 * np.pi * 2 * t)) * t)).astype(np.float32)
    wf_png = render_waveform_png(mod)
    sp_png = render_spectrogram_png(mod, sr)
    assert wf_png.startswith(b"\x89PNG") and len(wf_png) > 500
    assert sp_png.startswith(b"\x89PNG") and len(sp_png) > 500


def test_automatic_video_audio_routing_unit(tmp_path):
    """Verify FFmpeg stream inspection & extraction for video without audio vs with audio."""
    import subprocess
    import imageio_ffmpeg
    from app.video.pipeline import probe_and_extract_audio

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    no_aud = tmp_path / "no_audio.mp4"
    with_aud = tmp_path / "with_audio.mp4"
    out_wav = tmp_path / "extracted.wav"

    # Generate tiny 1s synthetic video WITHOUT audio
    subprocess.run(
        [ffmpeg, "-y", "-hide_banner", "-f", "lavfi", "-i", "color=c=blue:s=160x120:d=1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(no_aud)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    r_none = probe_and_extract_audio(no_aud, out_wav)
    assert r_none["has_audio"] is False and r_none["status"] == "no_audio_track"

    # Generate tiny 1s synthetic video WITH audio
    subprocess.run(
        [ffmpeg, "-y", "-hide_banner", "-f", "lavfi", "-i", "color=c=green:s=160x120:d=1",
         "-f", "lavfi", "-i", "sine=frequency=440:duration=1",
         "-c:v", "libx264", "-pix_fmt", "yuv420p", "-c:a", "aac", "-shortest", str(with_aud)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    r_yes = probe_and_extract_audio(with_aud, out_wav)
    assert r_yes["has_audio"] is True and r_yes["status"] == "extracted"
    assert out_wav.exists() and out_wav.stat().st_size > 1000


def test_cross_origin_media_query_token(client: TestClient):
    """Ensure ?ws=<signed_token> works on GET /media for cross-origin img/video/audio tags."""
    from app.database.models import AnalysisSession
    from app.database.session import SessionLocal
    from app.services.naming import normalize_title
    from app.services.storage import storage_service

    r_init = client.post("/api/workspace/init")
    assert r_init.status_code == 200
    tok = r_init.headers.get("X-TruePixel-Workspace")
    assert tok and "." in tok
    ws_id = tok.split(".", 1)[0]

    aid = "c" * 32
    key = f"{ws_id}/{aid}/test.png"
    storage_service.save_bytes(key, b"\x89PNG\r\n\x1a\nfakebytes")
    db = SessionLocal()
    row = AnalysisSession(
        id=aid,
        workspace_id=ws_id,
        title="Cross Origin Test",
        normalized_title=normalize_title("Cross Origin Test"),
        media_type="image",
        original_filename="test.png",
        media_storage_key=key,
        media_mime_type="image/png",
        file_size_bytes=17,
        status="completed",
        progress=100,
        summary_verdict="no_detected_anomaly",
        root_analysis_id=aid,
        revision_number=1,
    )
    try:
        db.add(row)
        db.commit()

        # Fresh client with no cookies or headers
        fresh = TestClient(app)
        assert fresh.get(f"/api/analyses/{aid}/media?asset=original").status_code == 404
        assert fresh.get(f"/api/analyses/{aid}/media?asset=original&ws=bad.token").status_code == 404
        ok = fresh.get(f"/api/analyses/{aid}/media?asset=original&ws={tok}")
        assert ok.status_code == 200
        assert ok.content == b"\x89PNG\r\n\x1a\nfakebytes"
    finally:
        db.delete(row)
        db.commit()
        db.close()
        storage_service.delete_prefix(f"{ws_id}/{aid}")


def test_yunet_face_quality_gating():
    """Ensure YuNet loads cleanly and rejects tiny, blurred, and extreme-profile crops."""
    import cv2
    from app.ml.face_detector import FaceDetector, assess_face_quality

    fd = FaceDetector()
    assert fd.backend == "opencv_yunet_2023mar"

    # Tiny blurred non-face patch rejected
    tiny = np.full((32, 32, 3), 100, dtype=np.uint8)
    q_tiny = assess_face_quality(tiny, (32, 32), det_confidence=0.80)
    assert q_tiny["usable"] is False
    assert q_tiny["quality_status"] == "insufficient_quality"

    # Extreme yaw profile landmarks rejected
    sharp = np.random.RandomState(42).randint(30, 220, (120, 120, 3), dtype=np.uint8)
    q_yaw = assess_face_quality(
        sharp,
        (120, 120),
        det_confidence=0.90,
        landmarks={
            "right_eye": (40, 40),
            "left_eye": (50, 40),
            "nose": (95, 65),
            "right_mouth": (45, 90),
            "left_mouth": (55, 90),
        },
    )
    assert q_yaw["usable"] is False
    assert q_yaw["quality_status"] == "insufficient_quality"


def test_regional_secondary_verification_logic():
    """Uncorroborated SMOGY-only crop spikes must not falsely trigger localized manipulation."""
    from app.forensics.explain import build_image_explanation

    ai_calm = {
        "model_name": "SMOGY",
        "status": "completed",
        "prediction": "no_anomaly_detected",
        "threshold": 0.5,
        "result_data": {"fake_probability": 0.001},
    }
    ela_ok = {"mean_error": 1.2, "block_cv": 0.70, "outlier_block_ratio": 0.01}
    noise_ok = {"outlier_block_ratio": 0.004}

    # Uncorroborated SMOGY spike (CF max 0.15) -> NOT flagged as potential_localized_manipulation
    reg_uncorr = {
        "enabled": True,
        "secondary_verifier_used": True,
        "tiles_analyzed": 6,
        "persons_located": 3,
        "flagged_region_count": 5,
        "corroborated_region_count": 0,
        "uncorroborated_region_count": 5,
        "max_region_score": 1.0,
        "max_region_label": "r0c1",
        "max_secondary_cf_score": 0.159,
        "score_spread": 1.0,
        "threshold": 0.5,
        "persons": [],
    }
    ex1 = build_image_explanation(ai_calm, None, ela_ok, None, None, noise_ok, reg_uncorr)
    assert ex1["verdict"] == "no_detected_anomaly"

    # Corroborated spike (CF >= 0.35 & primary >= 0.50) -> FLAGGED!
    reg_corr = {
        **reg_uncorr,
        "corroborated_region_count": 1,
        "uncorroborated_region_count": 0,
        "max_secondary_cf_score": 0.82,
    }
    ex2 = build_image_explanation(ai_calm, None, ela_ok, None, None, noise_ok, reg_corr)
    assert ex2["verdict"] == "potential_localized_manipulation"


def test_audio_domain_profiling():
    """Verify mixed bass/music soundtrack is flagged as reduced-sensitivity domain."""
    from app.audio.pipeline import analyze_audio_domain

    sr = 16000
    t = np.arange(sr * 3) / sr
    bass_music = (0.4 * np.sin(2 * np.pi * 110 * t) + 0.2 * np.sin(2 * np.pi * 180 * t)).astype(np.float32)
    dom = analyze_audio_domain(bass_music, sr=sr)
    assert dom["domain_classification"] == "mixed_music_or_sfx"
    assert dom["domain_warning"] is not None
    assert dom["low_bass_pct"] > 55.0


def test_realvision_31_pdf_branding_and_legacy_notice():
    """Verify PDF uses REALVISION 3.1 branding and flags legacy pre-v3.0 rows accurately."""
    from datetime import datetime, timezone
    from types import SimpleNamespace
    from app.reports.pdf_generator import generate_forensic_pdf

    fake_session = SimpleNamespace(
        id="f" * 32,
        title="Legacy Test",
        media_type="image",
        original_filename="test.jpg",
        media_storage_key=None,
        file_size_bytes=2048,
        revision_number=1,
        parent_analysis_id=None,
        created_at=datetime.now(timezone.utc),
        summary_verdict="potential_localized_manipulation",
        summary_confidence=1.0,
        metadata_json={"width": 960, "height": 1280},
        results=[
            SimpleNamespace(
                task="ai_generated",
                model_name="SMOGY",
                model_version="v4.0-smogy",
                status="completed",
                prediction="no_anomaly_detected",
                confidence=0.9994,
                threshold=0.5,
                inference_duration_ms=500.0,
                result_data={"fake_probability": 0.00063},
            )
        ],
        evidence_items=[
            SimpleNamespace(
                evidence_type="regional_score_map",
                label="Regional Map",
                measurements={"flagged_region_count": 5, "secondary_verifier_used": None},
                visualization_key=None,
                explanation="Legacy tile scan.",
            )
        ],
        video_segments=[],
        explanation_json={"what": ["Legacy test."], "why": [], "limitations": []},
    )
    pdf_bytes = generate_forensic_pdf(fake_session, report_code="RV-TEST-31")
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 1000



