"""
Live End-to-End Verification Script for TRUEPIXEL Backend.
Tests real image inference, video job polling, forensic outputs, PDF reports,
search, rename, workspace isolation, and deletion against a live server.
"""

import json
import sys
import time
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://127.0.0.1:8000"
SAMPLES = Path(__file__).resolve().parent.parent / "backend" / "data" / "tmp" / "samples"


def main() -> None:
    print(f"Running live E2E verification against {BASE}")
    c1 = httpx.Client(base_url=BASE, timeout=180.0)
    c2 = httpx.Client(base_url=BASE, timeout=30.0)

    # 1. Health & performance
    r = c1.get("/health")
    assert r.status_code == 200, r.text
    print("[PASS] GET /health ->", r.json()["status"])

    r = c1.get("/api/models/performance")
    assert r.status_code == 200, r.text
    perf = r.json()
    print(f"[PASS] GET /api/models/performance -> evaluated={perf['evaluated']}, models={len(perf['models'])}")

    # Init two separate workspaces
    w1 = c1.post("/api/workspace/init")
    w2 = c2.post("/api/workspace/init")
    assert w1.status_code == 200 and w2.status_code == 200
    print("[PASS] Workspace isolation cookies initialized")

    # 2. Real Image Analysis
    img_path = SAMPLES / "sample_test.jpg"
    t0 = time.perf_counter()
    with img_path.open("rb") as f:
        ri = c1.post("/api/analysis/image", files={"file": ("sample_test.jpg", f, "image/jpeg")})
    assert ri.status_code == 201, f"Image analysis failed: {ri.status_code} {ri.text}"
    img_doc = ri.json()
    img_id = img_doc["id"]
    print(f"[PASS] POST /api/analysis/image ({time.perf_counter()-t0:.2f}s) -> verdict={img_doc['summary_verdict']}, results={len(img_doc['results'])}, evidence={len(img_doc['evidence_items'])}")
    for res in img_doc["results"]:
        print(f"       Model: {res['model_name']} | status={res['status']} | pred={res['prediction']} | lat={res['inference_duration_ms']}ms")

    # Verify forensic media asset serves
    for ev in img_doc["evidence_items"]:
        if ev["visualization_url"]:
            rm = c1.get(ev["visualization_url"])
            assert rm.status_code == 200 and len(rm.content) > 100, f"Asset failed: {ev['visualization_url']}"
    print("[PASS] All generated forensic PNG visualizations served cleanly")

    # 3. Search, Rename, PDF Report
    rs = c1.get("/api/analyses?q=sample")
    assert rs.status_code == 200 and rs.json()["total"] >= 1
    rp = c1.patch(f"/api/analyses/{img_id}", json={"title": "E2E Verified Image"})
    assert rp.status_code == 200 and rp.json()["title"] == "E2E Verified Image"
    print("[PASS] Search and Rename (PATCH) verified")

    rpdf = c1.get(f"/api/analyses/{img_id}/report")
    assert rpdf.status_code == 200 and rpdf.content.startswith(b"%PDF")
    print(f"[PASS] Image PDF report generated ({len(rpdf.content)} bytes, valid %PDF header)")

    # 4. Workspace Isolation check
    iso = c2.get(f"/api/analyses/{img_id}")
    assert iso.status_code == 404, f"Isolation breach! got {iso.status_code}"
    iso_del = c2.delete(f"/api/analyses/{img_id}")
    assert iso_del.status_code == 404
    print("[PASS] Cross-workspace isolation enforced (404 on read & delete)")

    # 5. Real Video Analysis job + polling + PDF
    vid_path = SAMPLES / "sample_test.mp4"
    with vid_path.open("rb") as f:
        rv = c1.post("/api/analysis/video", files={"file": ("sample_test.mp4", f, "video/mp4")})
    assert rv.status_code == 202, f"Video enqueue failed: {rv.status_code} {rv.text}"
    job_id = rv.json()["job_id"]
    print(f"[PASS] POST /api/analysis/video -> 202 job_id={job_id}")

    deadline = time.time() + 180
    vid_doc = None
    while time.time() < deadline:
        rj = c1.get(f"/api/jobs/{job_id}")
        assert rj.status_code == 200
        jb = rj.json()
        print(f"       job status={jb['status']} progress={jb['progress']}% stage={jb['stage']}")
        if jb["status"] == "completed":
            vid_doc = jb["analysis"]
            break
        if jb["status"] == "failed":
            raise AssertionError(f"Video job failed: {jb['error_message']}")
        time.sleep(2.0)

    assert vid_doc is not None, "Video job timed out"
    print(f"[PASS] Video completed -> verdict={vid_doc['summary_verdict']}, segments={len(vid_doc['video_segments'])}")
    rvpdf = c1.get(f"/api/analyses/{vid_doc['id']}/report")
    assert rvpdf.status_code == 200 and rvpdf.content.startswith(b"%PDF")
    print(f"[PASS] Video PDF report generated ({len(rvpdf.content)} bytes)")

    # Leave the two E2E records intact? Better clean up via DELETE to verify deletion works!
    # We'll verify delete on video and keep one? Actually test delete on BOTH, then let browser test inspect fresh UI or keep none.
    d1 = c1.delete(f"/api/analyses/{img_id}")
    d2 = c1.delete(f"/api/analyses/{vid_doc['id']}")
    assert d1.status_code == 204 and d2.status_code == 204
    print("[PASS] Delete (DELETE) verified for both image and video sessions")

    print("\nALL LIVE E2E VERIFICATIONS PASSED!")


if __name__ == "__main__":
    main()
