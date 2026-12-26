import json
import sqlite3
from pathlib import Path

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL\backend\data")
BACKUP_DB = BASE / "backup_before_history_fix_20261227_011038" / "truepixel.db"
STORAGE = BASE / "storage"

conn = sqlite3.connect(str(BACKUP_DB))
conn.row_factory = sqlite3.Row
cur = conn.cursor()

rows = cur.execute("SELECT * FROM analysis_sessions ORDER BY created_at DESC").fetchall()
print(f"Checking storage keys for {len(rows)} sessions under {STORAGE}...")
for r in rows:
    d = dict(r)
    aid = d["id"]
    mk = d.get("media_storage_key")
    mk_ok = bool(mk) and (STORAGE / mk).exists()
    ev_rows = cur.execute("SELECT evidence_type, visualization_key FROM forensic_evidence WHERE analysis_id=?", (aid,)).fetchall()
    ev_missing = [ev["evidence_type"] for ev in ev_rows if ev["visualization_key"] and not (STORAGE / ev["visualization_key"]).exists()]
    seg_rows = cur.execute("SELECT representative_frame_key, representative_heatmap_key FROM video_segments WHERE analysis_id=?", (aid,)).fetchall()
    seg_missing = 0
    for s in seg_rows:
        for col in ("representative_frame_key", "representative_heatmap_key"):
            k = s[col]
            if k and not (STORAGE / k).exists():
                seg_missing += 1
    print(f"- {aid[:8]} | {d['media_type']} | {d['title']!r} | media_ok={mk_ok} ({mk}) | ev_missing={ev_missing} | seg_missing={seg_missing}")
conn.close()
