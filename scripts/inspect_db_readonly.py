import json
import sqlite3
from pathlib import Path

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL\backend\data")
BACKUP_DB = BASE / "backup_before_history_fix_20261227_011038" / "truepixel.db"

conn = sqlite3.connect(str(BACKUP_DB))
conn.row_factory = sqlite3.Row
cur = conn.cursor()

for t in ["analysis_sessions", "analysis_results", "forensic_evidence", "video_segments", "reports"]:
    cols = [r[1] for r in cur.execute(f"PRAGMA table_info({t})").fetchall()]
    print(f"Schema {t}: {cols}")

rows = cur.execute("SELECT * FROM analysis_sessions ORDER BY created_at DESC").fetchall()
storage = BASE / "storage"
print(f"\nTotal analysis_sessions: {len(rows)}")
for r in rows:
    d = dict(r)
    aid = d["id"]
    res_rows = cur.execute("SELECT * FROM analysis_results WHERE analysis_id=?", (aid,)).fetchall()
    ev_rows = cur.execute("SELECT * FROM forensic_evidence WHERE analysis_id=?", (aid,)).fetchall()
    seg_rows = cur.execute("SELECT * FROM video_segments WHERE analysis_id=?", (aid,)).fetchall()
    meta = json.loads(d["metadata_json"]) if isinstance(d.get("metadata_json"), str) and d["metadata_json"] else d.get("metadata_json")
    expl = json.loads(d["explanation_json"]) if isinstance(d.get("explanation_json"), str) and d["explanation_json"] else d.get("explanation_json")
    mp = d.get("media_path") or d.get("storage_path")
    media_ok = bool(mp) and ((storage / mp).exists() or Path(mp).exists())
    versions = sorted({(dict(rr).get("model_version") or "None") for rr in res_rows})
    missing_ev = []
    for ev in ev_rows:
        ed = dict(ev)
        vp = ed.get("visualization_path")
        if vp and not (storage / vp).exists() and not Path(vp).exists():
            missing_ev.append(ed.get("evidence_type"))
    missing_seg = 0
    for sr in seg_rows:
        sd = dict(sr)
        for col in ("representative_frame_path", "representative_heatmap_path"):
            vp = sd.get(col)
            if vp and not (storage / vp).exists() and not Path(vp).exists():
                missing_seg += 1
    print(f"\n- {aid} | {d['media_type']} | {d['status']} | {d['title']!r} | ver={versions}")
    print(f"    file={d['original_filename']} | media_ok={media_ok} (mp={mp}) | results={len(res_rows)} | ev={len(ev_rows)} (missing={missing_ev}) | segs={len(seg_rows)} (missing_files={missing_seg}) | verdict={d['summary_verdict']}")
    if d["media_type"] == "video":
        print(f"    video meta duration_s={meta.get('duration_s') if isinstance(meta, dict) else None}, analyzed_frames={meta.get('analyzed_frames') if isinstance(meta, dict) else None}")
    if isinstance(meta, dict) and d["media_type"] == "image":
        print(f"    image meta keys={sorted(meta.keys())}")
    for rr in res_rows:
        rd = dict(rr)
        print(f"    result: task={rd.get('task')} model={rd.get('model_name')} v={rd.get('model_version')} status={rd.get('status')} pred={rd.get('prediction')} conf={rd.get('confidence')} thr={rd.get('threshold')}")
    ev_types = [dict(ev).get("evidence_type") for ev in ev_rows]
    print(f"    ev_types={ev_types}")

conn.close()
