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
    assert body["service"] == "TRUEPIXEL"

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
