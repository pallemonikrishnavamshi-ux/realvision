"""Live end-to-end verification of Audio Deepfake Detection (v5.0-xlsr) on disposable workspace."""
import io
import json
import sqlite3
import sys
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import soundfile as sf

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL")
sys.path.insert(0, str(BASE / "backend"))
from app.core.config import get_settings
from app.core.security import _sign_workspace

API = "http://127.0.0.1:8000"
DB_PATH = BASE / "backend" / "data" / "truepixel.db"
PILOT = BASE / "evaluation" / "audio_pilot"


def multipart_upload(url, filename, content, mime, headers):
    boundary = "----TruePixelAudio" + uuid.uuid4().hex
    body = b"".join([
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'.encode(),
        f"Content-Type: {mime}\r\n\r\n".encode(),
        content,
        f"\r\n--{boundary}--\r\n".encode(),
    ])
    req = urllib.request.Request(url, data=body, headers={**headers, "Content-Type": f"multipart/form-data; boundary={boundary}"}, method="POST")
    with urllib.request.urlopen(req, timeout=180) as r:
        return r.status, json.loads(r.read())


def main():
    health = json.loads(urllib.request.urlopen(f"{API}/health", timeout=10).read())
    assert health["limits"]["audio_enabled"] is True, f"audio_enabled not true: {health}"
    print(f"[PASS] /health audio_enabled=True (limits={health['limits']})")

    conn = sqlite3.connect(str(DB_PATH))
    orig_count = conn.execute("SELECT COUNT(*) FROM analysis_sessions").fetchone()[0]
    conn.close()

    ws_id = uuid.uuid4().hex
    hdr = {"Cookie": f"{get_settings().workspace_cookie_name}={_sign_workspace(ws_id)}"}
    created = []
    try:
        # 1. Real speech FLAC
        real_clip = sorted((PILOT / "real").glob("*.flac"))[0]
        st, res_r = multipart_upload(f"{API}/api/analysis/audio?title=Live%20Real%20Audio", real_clip.name, real_clip.read_bytes(), "audio/flac", hdr)
        assert st == 201 and res_r["status"] == "completed"
        created.append(res_r["id"])
        ev_types = {e["evidence_type"] for e in res_r["evidence_items"]}
        assert "audio_waveform" in ev_types and "audio_spectrogram" in ev_types
        pdf_r = urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{res_r['id']}/report", headers=hdr)).read()
        assert pdf_r.startswith(b"%PDF")
        print(f"[PASS] Real audio '{real_clip.name}': verdict={res_r['summary_verdict']}, score={res_r['summary_confidence']}, segs={len(res_r['video_segments'])}, PDF={len(pdf_r)}B")

        # 2. Fake speech FLAC
        fake_clip = sorted((PILOT / "fake").glob("*.flac"))[0]
        st_f, res_f = multipart_upload(f"{API}/api/analysis/audio?title=Live%20Fake%20Audio", fake_clip.name, fake_clip.read_bytes(), "audio/flac", hdr)
        assert st_f == 201 and res_f["status"] == "completed"
        created.append(res_f["id"])
        pdf_f = urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{res_f['id']}/report", headers=hdr)).read()
        assert pdf_f.startswith(b"%PDF")
        print(f"[PASS] Fake audio '{fake_clip.name}': verdict={res_f['summary_verdict']}, score={res_f['summary_confidence']}, segs={len(res_f['video_segments'])}, PDF={len(pdf_f)}B")

        # 3. Silent WAV -> MUST return insufficient_speech (NOT no_detected_anomaly!)
        buf = io.BytesIO()
        sf.write(buf, np.zeros(16000 * 3, dtype=np.float32), 16000, format="WAV")
        st_s, res_s = multipart_upload(f"{API}/api/analysis/audio?title=Live%20Silence", "silence.wav", buf.getvalue(), "audio/wav", hdr)
        assert st_s == 201 and res_s["summary_verdict"] == "insufficient_speech"
        created.append(res_s["id"])
        print(f"[PASS] Silent WAV handled responsibly: verdict={res_s['summary_verdict']}, score={res_s['summary_confidence']}")

        # 4. Audio Re-analyze -> Rev 2 without re-uploading!
        re_req = urllib.request.Request(f"{API}/api/analyses/{res_r['id']}/reanalyze", headers=hdr, method="POST")
        re_res = json.loads(urllib.request.urlopen(re_req, timeout=180).read())
        assert re_res["status"] == "completed" and re_res["analysis"]["revision_number"] == 2
        created.append(re_res["analysis_id"])
        revs = json.loads(urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{res_r['id']}/revisions", headers=hdr)).read())
        assert len(revs["revisions"]) == 2
        print(f"[PASS] Audio Re-analyze: Rev 2 id={re_res['analysis_id'][:8]}, title={re_res['analysis']['title']!r}, total_revs={len(revs['revisions'])}")

        # 5. Confirm /api/models lists audio_deepfake model
        mods = json.loads(urllib.request.urlopen(f"{API}/api/models", timeout=10).read())["models"]
        assert any(m["task"] == "audio_deepfake" for m in mods)
        print(f"[PASS] /api/models includes audio_deepfake ({len(mods)} total models)")

    finally:
        for cid in created:
            try:
                urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{cid}", headers=hdr, method="DELETE"), timeout=15)
            except Exception:
                pass
        conn = sqlite3.connect(str(DB_PATH))
        after_count = conn.execute("SELECT COUNT(*) FROM analysis_sessions").fetchone()[0]
        conn.close()
        print(f"[CLEANUP] Deleted disposable audio test sessions ({len(created)}). DB rows restored: {after_count} (was {orig_count})")


if __name__ == "__main__":
    main()
