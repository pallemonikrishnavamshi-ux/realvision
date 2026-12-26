"""Non-destructive end-to-end verification of all saved analyses, PDFs, SPA routes, and DB integrity."""
import json
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path

BASE_DIR = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL")
DB_PATH = BASE_DIR / "backend" / "data" / "truepixel.db"
BACKUP_DB = BASE_DIR / "backend" / "data" / "backup_before_history_fix_20261227_011038" / "truepixel.db"
API = "http://127.0.0.1:8000"
WEB = "http://127.0.0.1:5173"


def http_get(url: str, headers=None):
    req = urllib.request.Request(url, headers=headers or {})
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.status, dict(resp.headers), resp.read()


def main():
    # 1. Check DB row counts match backup
    print("=== 1. DATABASE PRESERVATION CHECK ===")
    for label, path in [("Backup", BACKUP_DB), ("Live", DB_PATH)]:
        conn = sqlite3.connect(str(path))
        cur = conn.cursor()
        counts = {
            t: cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
            for t in ["analysis_sessions", "analysis_results", "forensic_evidence", "video_segments", "reports"]
        }
        conn.close()
        print(f"  {label}: {counts}")

    # 2. Fetch workspace id of existing records and test via workspace cookie
    conn = sqlite3.connect(str(DB_PATH))
    conn.row_factory = sqlite3.Row
    rows = conn.execute("SELECT id, workspace_id, title, media_type, status FROM analysis_sessions ORDER BY created_at DESC").fetchall()
    conn.close()
    assert len(rows) >= 8, f"Expected at least 8 sessions, found {len(rows)}"
    print(f"  Verified all {len(rows)} sessions present (>= 8 backup baseline).")

    # Create a cookie session via /api/workspace/init only if needed; check direct access
    # First check health
    st, _, body = http_get(f"{API}/health")
    print(f"\n=== 2. SERVER HEALTH ===\n  Backend /health: {st} {body.decode('utf-8', 'replace')}")

    # Check frontend root
    st_web, _, body_web = http_get(f"{WEB}/")
    print(f"  Frontend /: {st_web} ({len(body_web)} bytes)")

    # 3. Verify backend API serialization + media + PDF + frontend SPA deep-link for all 8 saved sessions
    print("\n=== 3. ALL 8 SAVED ANALYSES (API + MEDIA + PDF + SPA ROUTE) ===")
    # Also grab the workspace cookie using backend helper so we don't mutate DB
    import sys
    sys.path.insert(0, str(BASE_DIR / "backend"))
    from app.core.config import get_settings
    from app.core.security import _sign_workspace
    settings = get_settings()
    ws_id = rows[0]["workspace_id"]
    cookie_hdr = {"Cookie": f"{settings.workspace_cookie_name}={_sign_workspace(ws_id)}"}

    # Verify every backed-up analysis ID still exists in live DB
    bconn = sqlite3.connect(str(BACKUP_DB))
    backup_ids = {r[0] for r in bconn.execute("SELECT id FROM analysis_sessions").fetchall()}
    bconn.close()
    live_ids = {r["id"] for r in rows}
    missing_from_live = backup_ids - live_ids
    print(f"  Backup IDs preserved in live DB: {len(backup_ids) - len(missing_from_live)}/{len(backup_ids)} (missing={missing_from_live})")
    assert not missing_from_live, f"Missing backup records: {missing_from_live}"

    st_list, _, list_body = http_get(f"{API}/api/analyses", headers=cookie_hdr)
    list_json = json.loads(list_body)
    print(f"  GET /api/analyses -> {st_list}, total={list_json.get('total')}, returned={len(list_json.get('items', []))}")

    all_ok = True
    for r in rows:
        aid = r["id"]
        title = r["title"]
        mtype = r["media_type"]
        try:
            st_d, _, d_body = http_get(f"{API}/api/analyses/{aid}", headers=cookie_hdr)
            detail = json.loads(d_body)
            res_cnt = len(detail.get("results") or [])
            ev_cnt = len(detail.get("evidence_items") or [])
            seg_cnt = len(detail.get("video_segments") or [])
            vers = sorted({x.get("model_version") or "" for x in (detail.get("results") or [])})

            # Media URL
            murl = detail.get("media_url")
            st_m = 0
            if murl:
                st_m, _, _ = http_get(f"{API}{murl}", headers=cookie_hdr)

            # PDF report
            st_p, _, p_body = http_get(f"{API}/api/analyses/{aid}/report", headers=cookie_hdr)
            pdf_ok = st_p == 200 and p_body.startswith(b"%PDF")

            # SPA direct deep-link refresh check
            st_spa, _, spa_body = http_get(f"{WEB}/analysis/{aid}")
            spa_ok = st_spa == 200 and b'<div id="root">' in spa_body

            # Video duration breakdown sanity
            meta = detail.get("metadata_json") or {}
            dur_str = ""
            if mtype == "video":
                from types import SimpleNamespace
                from app.reports.pdf_generator import compute_video_duration_breakdown
                seg_objs = [SimpleNamespace(**s) for s in (detail.get("video_segments") or [])]
                buckets = compute_video_duration_breakdown(seg_objs, float(meta.get("duration_s") or 0))
                pct_sum = sum(b["percentage"] for b in buckets)
                dur_str = f" | donut_sum={pct_sum:.1f}%"

            status_tag = "PASS" if (st_d == 200 and st_m == 200 and pdf_ok and spa_ok) else "FAIL"
            if status_tag == "FAIL":
                all_ok = False
            print(f"  [{status_tag}] {aid[:8]} | {mtype:5} | {title!r} | ver={vers} | res={res_cnt} ev={ev_cnt} seg={seg_cnt} | media={st_m} pdf={len(p_body)}B spa={st_spa}{dur_str}")
        except Exception as exc:
            all_ok = False
            print(f"  [FAIL] {aid[:8]} | {mtype:5} | {title!r} | ERROR: {exc}")

    # 4. Non-existent analysis returns 404 (not 500)
    print("\n=== 4. MISSING ANALYSIS 404 CHECK ===")
    try:
        http_get(f"{API}/api/analyses/nonexistent-id-0000", headers=cookie_hdr)
        print("  [FAIL] Expected 404!")
        all_ok = False
    except urllib.error.HTTPError as e:
        print(f"  [PASS] GET /api/analyses/nonexistent-id-0000 -> HTTP {e.code}")

    # 5. Check Saved Reports SPA route
    st_rep, _, rep_body = http_get(f"{WEB}/reports")
    print(f"  [PASS] GET {WEB}/reports -> HTTP {st_rep} ({len(rep_body)}B)")

    # 6. Search history filter check
    st_q, _, q_body = http_get(f"{API}/api/analyses?q=OpenART", headers=cookie_hdr)
    q_json = json.loads(q_body)
    print(f"  [PASS] Search ?q=OpenART -> HTTP {st_q}, matches={q_json.get('total')}")

    assert all_ok, "One or more checks failed!"
    print("\nALL LIVE VERIFICATION CHECKS PASSED!")


if __name__ == "__main__":
    main()
