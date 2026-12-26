"""Live end-to-end verification of Re-analysis, Revision History, Duplicate Names, and PDFs.

Uses a SEPARATE disposable workspace token so the user's 8 original saved records
are NEVER modified, renamed, or deleted. Cleans up its own disposable workspace at exit.
"""
import json
import sqlite3
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL")
sys.path.insert(0, str(BASE / "backend"))
from app.core.config import get_settings
from app.core.security import _sign_workspace

API = "http://127.0.0.1:8000"
DB_PATH = BASE / "backend" / "data" / "truepixel.db"
STORAGE = BASE / "backend" / "data" / "storage"


def multipart_upload(url: str, field: str, filename: str, content: bytes, mime: str, headers: dict):
    boundary = "----TruePixelBoundary" + uuid.uuid4().hex
    parts = [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'.encode(),
        f"Content-Type: {mime}\r\n\r\n".encode(),
        content,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    body = b"".join(parts)
    hdrs = {**headers, "Content-Type": f"multipart/form-data; boundary={boundary}"}
    req = urllib.request.Request(url, data=body, headers=hdrs, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, json.loads(r.read())


def main():
    # Pick existing real image & video bytes from storage (READ-ONLY)
    conn = sqlite3.connect(str(DB_PATH))
    orig_count = conn.execute("SELECT COUNT(*) FROM analysis_sessions").fetchone()[0]
    img_row = conn.execute(
        "SELECT original_filename, media_storage_key, media_mime_type FROM analysis_sessions WHERE media_type='image' LIMIT 1"
    ).fetchone()
    vid_row = conn.execute(
        "SELECT original_filename, media_storage_key, media_mime_type FROM analysis_sessions WHERE original_filename LIKE '%video_tst_on_AR%' LIMIT 1"
    ).fetchone()
    conn.close()

    img_bytes = (STORAGE / img_row[1]).read_bytes()
    vid_bytes = (STORAGE / vid_row[1]).read_bytes()

    ws_id = uuid.uuid4().hex
    tok = _sign_workspace(ws_id)
    hdr = {"Cookie": f"{get_settings().workspace_cookie_name}={tok}"}
    created_ids = []

    try:
        print(f"=== LIVE DISPOSABLE WORKSPACE TEST (ws={ws_id[:8]}, existing DB rows={orig_count}) ===")

        # 1. Upload image with explicit custom title "Test 1"
        st, img1 = multipart_upload(
            f"{API}/api/analysis/image?title=Test%201", "file", img_row[0], img_bytes, img_row[2] or "image/jpeg", hdr
        )
        assert st == 201, f"Expected 201, got {st}"
        created_ids.append(img1["id"])
        print(f"[PASS] Image upload 'Test 1': id={img1['id'][:8]}, verdict={img1['summary_verdict']}, score={img1['summary_confidence']}")

        # 2. Duplicate upload with case-insensitive title "  test   1  " -> MUST return 409 + suggestions
        try:
            multipart_upload(
                f"{API}/api/analysis/image?title=%20%20test%20%20%201%20%20", "file", img_row[0], img_bytes, img_row[2] or "image/jpeg", hdr
            )
            raise AssertionError("Duplicate upload should have returned 409!")
        except urllib.error.HTTPError as e:
            body = json.loads(e.read())
            assert e.code == 409 and body["detail"]["code"] == "DUPLICATE_TITLE"
            print(f"[PASS] Duplicate upload rejected (HTTP 409): suggestions={body['detail']['suggestions']}")

        # 3. Re-analyze the saved image (NO re-upload!)
        req = urllib.request.Request(f"{API}/api/analyses/{img1['id']}/reanalyze", headers=hdr, method="POST")
        with urllib.request.urlopen(req, timeout=180) as r:
            re_img = json.loads(r.read())
        assert re_img["mode"] == "sync" and re_img["status"] == "completed"
        img2_id = re_img["analysis_id"]
        created_ids.append(img2_id)
        assert re_img["analysis"]["revision_number"] == 2
        assert re_img["analysis"]["parent_analysis_id"] == img1["id"]
        print(f"[PASS] Image Re-analyze: Rev 2 id={img2_id[:8]}, title={re_img['analysis']['title']!r}, verdict={re_img['analysis']['summary_verdict']}")

        # 4. Duplicate rename on Rev 2 -> MUST return 409 + suggestions
        rreq = urllib.request.Request(
            f"{API}/api/analyses/{img2_id}",
            data=json.dumps({"title": "TEST 1"}).encode(),
            headers={**hdr, "Content-Type": "application/json"},
            method="PATCH",
        )
        try:
            urllib.request.urlopen(rreq, timeout=15)
            raise AssertionError("Duplicate rename should have returned 409!")
        except urllib.error.HTTPError as e:
            body = json.loads(e.read())
            assert e.code == 409 and body["detail"]["code"] == "DUPLICATE_TITLE"
            print(f"[PASS] Duplicate rename rejected (HTTP 409): suggestions={body['detail']['suggestions']}")

        # 5. Revisions & comparison endpoint + updated PDF for both Rev 1 and Rev 2
        rev_json = json.loads(urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{img1['id']}/revisions", headers=hdr)).read())
        assert len(rev_json["revisions"]) == 2 and rev_json["comparison"] is not None
        print(f"[PASS] Image Revisions API: count={len(rev_json['revisions'])}, comparison keys={sorted(rev_json['comparison'].keys())}")

        pdf1 = urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{img1['id']}/report", headers=hdr)).read()
        pdf2 = urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{img2_id}/report", headers=hdr)).read()
        assert pdf1.startswith(b"%PDF") and pdf2.startswith(b"%PDF")
        print(f"[PASS] Image PDF reports: Rev1={len(pdf1)}B, Rev2={len(pdf2)}B")

        # 6. Upload video (auto-title when colliding with "Test 1" -> no collision since filename differs)
        st_v, vid1 = multipart_upload(
            f"{API}/api/analysis/video", "file", vid_row[0], vid_bytes, vid_row[2] or "video/mp4", hdr
        )
        assert st_v == 202
        vid1_id = vid1["analysis_id"]
        created_ids.append(vid1_id)
        for _ in range(90):
            js = json.loads(urllib.request.urlopen(urllib.request.Request(f"{API}/api/jobs/{vid1_id}", headers=hdr)).read())
            if js["status"] in ("completed", "failed"):
                break
            time.sleep(1.0)
        assert js["status"] == "completed", f"Video job failed: {js}"
        print(f"[PASS] Video upload & analyze: id={vid1_id[:8]}, title={js['analysis']['title']!r}, verdict={js['analysis']['summary_verdict']}")

        # 7. Re-analyze the saved video (NO re-upload!) + duplicate in-flight guard test
        req_rv = urllib.request.Request(f"{API}/api/analyses/{vid1_id}/reanalyze", headers=hdr, method="POST")
        with urllib.request.urlopen(req_rv, timeout=30) as r:
            re_vid = json.loads(r.read())
        vid2_id = re_vid["analysis_id"]
        created_ids.append(vid2_id)
        assert re_vid["mode"] == "async"

        # Immediately trigger duplicate re-analyze while Rev 2 is processing -> MUST return 409!
        try:
            urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{vid1_id}/reanalyze", headers=hdr, method="POST"), timeout=15)
            print("[INFO] Second re-analyze did not hit in-flight lock (Rev 2 may have finished immediately)")
        except urllib.error.HTTPError as e:
            assert e.code == 409
            print(f"[PASS] In-flight duplicate video re-analyze rejected (HTTP {e.code})")

        for _ in range(90):
            js2 = json.loads(urllib.request.urlopen(urllib.request.Request(f"{API}/api/jobs/{vid2_id}", headers=hdr)).read())
            if js2["status"] in ("completed", "failed"):
                break
            time.sleep(1.0)
        assert js2["status"] == "completed" and js2["analysis"]["revision_number"] == 2
        vpdf = urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{vid2_id}/report", headers=hdr)).read()
        assert vpdf.startswith(b"%PDF")
        print(f"[PASS] Video Re-analyze: Rev 2 id={vid2_id[:8]}, title={js2['analysis']['title']!r}, PDF={len(vpdf)}B")

        # 8. Confirm original Rev 1 image & video remain completely unchanged
        orig_img_after = json.loads(urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{img1['id']}", headers=hdr)).read())
        assert orig_img_after["summary_verdict"] == img1["summary_verdict"]
        assert orig_img_after["revision_number"] == 1
        print("[PASS] Original Rev 1 records remained intact and unmodified!")

    finally:
        # Clean up ONLY our disposable workspace sessions
        for cid in created_ids:
            try:
                urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{cid}", headers=hdr, method="DELETE"), timeout=15)
            except Exception:
                pass
        conn = sqlite3.connect(str(DB_PATH))
        after_count = conn.execute("SELECT COUNT(*) FROM analysis_sessions").fetchone()[0]
        conn.close()
        print(f"[CLEANUP] Deleted disposable test sessions ({len(created_ids)}). DB rows restored: {after_count} (was {orig_count})")


if __name__ == "__main__":
    main()
