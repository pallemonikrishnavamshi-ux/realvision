import hashlib
import json
import sqlite3
from pathlib import Path

root = Path(__file__).resolve().parent.parent
db = root / "backend/data/truepixel.db"
storage = root / "backend/data/storage"

conn = sqlite3.connect(str(db))
conn.row_factory = sqlite3.Row
rows = conn.execute(
    "SELECT id, title, original_filename, media_type, media_storage_key, summary_verdict, summary_confidence, created_at FROM analysis_sessions ORDER BY created_at DESC"
).fetchall()
print(f"TOTAL DB SESSIONS: {len(rows)}")
for r in rows:
    p = (storage / r["media_storage_key"]) if r["media_storage_key"] else None
    exists = bool(p and p.exists())
    sha = hashlib.sha256(p.read_bytes()).hexdigest() if exists else "MISSING"
    print(f"\nID: {r['id']} | {r['media_type']} | {r['original_filename']} | verdict={r['summary_verdict']} | conf={r['summary_confidence']}")
    print(f"  created={r['created_at']} | exists={exists} | sha256={sha}")
    if exists:
        print(f"  path={p}")
    for rr in conn.execute("SELECT task, model_name, status, prediction, confidence, threshold, result_data FROM analysis_results WHERE analysis_id=?", (r["id"],)):
        print(f"  RES [{rr['task']}] {rr['model_name']} | pred={rr['prediction']} | thr={rr['threshold']} | data={rr['result_data']}")
    for ev in conn.execute("SELECT evidence_type, measurements FROM forensic_evidence WHERE analysis_id=? AND evidence_type='regional_score_map'", (r["id"],)):
        m = json.loads(ev["measurements"]) if ev["measurements"] else {}
        print(f"  REGIONAL: flagged={m.get('flagged_region_count')} peak={m.get('max_region_label')} ({m.get('max_region_score')}) tiles={m.get('tiles_analyzed')} persons={m.get('persons_located')}")
conn.close()
