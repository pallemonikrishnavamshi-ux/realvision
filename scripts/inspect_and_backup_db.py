import os
import shutil
import sqlite3
from datetime import datetime
from pathlib import Path

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL\backend\data")
DB_PATH = BASE / "truepixel.db"
STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
BACKUP_DIR = BASE / f"backup_before_history_fix_{STAMP}"
BACKUP_DIR.mkdir(parents=True, exist_ok=True)
BACKUP_DB = BACKUP_DIR / "truepixel.db"

# Safe online SQLite backup (captures WAL cleanly)
src = sqlite3.connect(str(DB_PATH))
dst = sqlite3.connect(str(BACKUP_DB))
src.backup(dst)
dst.close()
src.close()
print(f"DB backed up safely to: {BACKUP_DB} ({BACKUP_DB.stat().st_size} bytes)")

conn = sqlite3.connect(str(BACKUP_DB))
conn.row_factory = sqlite3.Row
cur = conn.cursor()

tables = [r[0] for r in cur.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()]
print("Tables:", tables)
for t in tables:
    cnt = cur.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
    print(f"  {t}: {cnt} rows")

print("\n--- ANALYSES ---")
import json
rows = cur.execute("SELECT * FROM analyses ORDER BY created_at DESC").fetchall()
storage = BASE / "storage"
for r in rows:
    d = dict(r)
    aid = d["id"]
    res_rows = cur.execute("SELECT task, model_name, model_version, status, prediction FROM analysis_results WHERE analysis_id=?", (aid,)).fetchall()
    ev_rows = cur.execute("SELECT evidence_type, visualization_path FROM forensic_evidence WHERE analysis_id=?", (aid,)).fetchall()
    seg_rows = cur.execute("SELECT start_time_s, end_time_s, category, representative_frame_path, representative_heatmap_path FROM video_segments WHERE analysis_id=?", (aid,)).fetchall()
    meta = None
    if d.get("metadata_json"):
        try:
            meta = json.loads(d["metadata_json"]) if isinstance(d["metadata_json"], str) else d["metadata_json"]
        except Exception as e:
            meta = f"PARSE_ERR: {e}"
    expl = None
    if d.get("explanation_json"):
        try:
            expl = json.loads(d["explanation_json"]) if isinstance(d["explanation_json"], str) else d["explanation_json"]
        except Exception as e:
            expl = f"PARSE_ERR: {e}"
    media_ok = bool(d.get("media_path")) and (storage / d["media_path"]).exists()
    # check if media_path is absolute or relative
    if not media_ok and d.get("media_path"):
        media_ok = Path(d["media_path"]).exists()
    versions = sorted({rr["model_version"] or "None" for rr in res_rows})
    missing_ev_files = 0
    for ev in ev_rows:
        vp = ev["visualization_path"]
        if vp and not (storage / vp).exists() and not Path(vp).exists():
            missing_ev_files += 1
    print(f"- {aid[:8]} | {d['media_type']} | {d['status']} | {d['title']!r} | ver={versions} | results={len(res_rows)} | ev={len(ev_rows)} (missing={missing_ev_files}) | segs={len(seg_rows)} | media_ok={media_ok} | has_meta={meta is not None} | has_expl={expl is not None} | created={d['created_at']}")
    if isinstance(meta, dict):
        if d["media_type"] == "video":
            print(f"    video meta keys={sorted(meta.keys())} duration_s={meta.get('duration_s')}")
    if d["media_type"] == "video" and len(seg_rows) == 0:
        print("    WARNING: video with 0 segments!")
    if isinstance(expl, str):
        print(f"    WARNING: explanation_json error: {expl}")
    if isinstance(meta, str):
        print(f"    WARNING: metadata_json error: {meta}")

conn.close()
