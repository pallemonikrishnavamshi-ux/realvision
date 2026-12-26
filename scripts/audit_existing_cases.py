"""Audits existing saved SQLite records for test_2.jpeg and OpenART_Shortfilm_1.mov."""

import json
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "backend" / "data" / "truepixel.db"
STORAGE = ROOT / "backend" / "data" / "storage"

conn = sqlite3.connect(str(DB))
conn.row_factory = sqlite3.Row

sessions = conn.execute(
    "SELECT * FROM analysis_sessions ORDER BY created_at DESC"
).fetchall()

print(f"TOTAL SESSIONS: {len(sessions)}\n")
for s in sessions:
    sd = dict(s)
    print("=" * 72)
    print(f"ID: {sd['id']}")
    print(f"FILE: {sd['original_filename']} | TYPE: {sd['media_type']} | STATUS: {sd['status']}")
    print(f"VERDICT: {sd['summary_verdict']} | CONF: {sd['summary_confidence']}")
    print(f"STORAGE KEY: {sd['media_storage_key']}")
    if sd["media_storage_key"]:
        p = STORAGE / sd["media_storage_key"]
        print(f"FILE EXISTS: {p.exists()} ({p.stat().st_size if p.exists() else 0} bytes) -> {p}")
    meta = json.loads(sd["metadata_json"]) if sd["metadata_json"] else {}
    tl = meta.pop("timeline_series", None)
    print(f"META: {json.dumps(meta, indent=2)}")

    res = conn.execute(
        "SELECT * FROM analysis_results WHERE analysis_id=?", (sd["id"],)
    ).fetchall()
    for r in res:
        rd = dict(r)
        print(f"  RESULT [{rd['task']}]: {rd['model_name']} | status={rd['status']} | pred={rd['prediction']} | conf={rd['confidence']} | thr={rd['threshold']} | lat={rd['inference_duration_ms']}ms")
        print(f"     data={rd['result_data']}")

    evs = conn.execute(
        "SELECT evidence_type, label, measurements FROM forensic_evidence WHERE analysis_id=?",
        (sd["id"],),
    ).fetchall()
    for e in evs:
        ed = dict(e)
        print(f"  EVIDENCE [{ed['evidence_type']}]: {ed['measurements']}")

    segs = conn.execute(
        "SELECT start_time_s, end_time_s, category, frame_count, avg_ai_score, avg_deepfake_score, max_score FROM video_segments WHERE analysis_id=? ORDER BY start_time_s",
        (sd["id"],),
    ).fetchall()
    if segs:
        print(f"  SEGMENTS ({len(segs)}):")
        for sg in segs:
            print("   ", dict(sg))

    if tl:
        ai_scores = [f["ai_score"] for f in tl if f["ai_score"] is not None]
        df_scores = [f["df_score"] for f in tl if f["df_score"] is not None]
        print(f"  TIMELINE ({len(tl)} frames):")
        for f in tl:
            print(f"    t={f['t']:5.1f}s | {f['category']:20s} | ai={f['ai_score']} | df={f['df_score']}")
        if ai_scores:
            ai_s = sorted(ai_scores)
            print(f"  AI SCORE DIST: min={ai_s[0]:.4f}, p25={ai_s[len(ai_s)//4]:.4f}, median={ai_s[len(ai_s)//2]:.4f}, p75={ai_s[(3*len(ai_s))//4]:.4f}, max={ai_s[-1]:.4f}")
            for thr in [0.01, 0.05, 0.10, 0.20, 0.30, 0.40, 0.50]:
                n_hit = sum(1 for x in ai_scores if x >= thr)
                print(f"    frames >= {thr:.2f}: {n_hit}/{len(ai_scores)} ({n_hit/len(ai_scores)*100:.1f}%)")
conn.close()
