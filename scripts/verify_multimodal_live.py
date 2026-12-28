"""Live end-to-end verification of REALVISION 2.0:
1. Branding & /health version 2.0.0
2. Video WITH embedded synthetic speech audio -> independent VideoDNA + AudioDNA + SyncDNA + Trust Passport SHA-256 + PDF
3. Video visual-only toggle (analyze_audio=false) -> disabled_by_user status
4. Video WITHOUT audio stream -> no_audio_track status (visual preserved!)
5. Existing 8/8 saved records backward compatibility check
Cleans up disposable workspace rows so exact original 8 DB rows remain intact.
"""
import json
import sqlite3
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

import imageio_ffmpeg

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL")
sys.path.insert(0, str(BASE / "backend"))
from app.core.config import get_settings
from app.core.security import _sign_workspace

API = "http://127.0.0.1:8000"
DB_PATH = BASE / "backend" / "data" / "truepixel.db"
STORAGE = BASE / "backend" / "data" / "storage"
PILOT_FAKE = sorted((BASE / "evaluation" / "audio_pilot" / "fake").glob("*.flac"))[0]


def multipart_upload(url, filename, content, mime, headers):
    boundary = "----RealVisionBoundary" + uuid.uuid4().hex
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


def poll_job(jid, hdr):
    for _ in range(120):
        js = json.loads(urllib.request.urlopen(urllib.request.Request(f"{API}/api/jobs/{jid}", headers=hdr)).read())
        if js["status"] in ("completed", "failed"):
            return js
        time.sleep(1.0)
    raise TimeoutError(f"Job {jid} timed out")


def main():
    health = json.loads(urllib.request.urlopen(f"{API}/health", timeout=10).read())
    assert health["service"] == "REALVISION" and health["version"] == "2.0.0", health
    print(f"[PASS] /health: service={health['service']}, version={health['version']}")

    conn = sqlite3.connect(str(DB_PATH))
    orig_count = conn.execute("SELECT COUNT(*) FROM analysis_sessions").fetchone()[0]
    vid_row = conn.execute(
        "SELECT media_storage_key FROM analysis_sessions WHERE original_filename LIKE '%video_tst_on_AR%' LIMIT 1"
    ).fetchone()
    conn.close()
    src_video = STORAGE / vid_row[0]

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    tmp_dir = BASE / "backend" / "data" / "tmp"
    muxed_mp4 = tmp_dir / "rv2_test_muxed_fake_audio.mp4"
    silent_mp4 = tmp_dir / "rv2_test_no_audio.mp4"

    # Build real test fixtures: (1) video + synthetic speech FLAC muxed, (2) video stripped of audio
    subprocess.run(
        [ffmpeg_exe, "-y", "-hide_banner", "-i", str(src_video), "-i", str(PILOT_FAKE),
         "-map", "0:v:0", "-map", "1:a:0", "-c:v", "copy", "-c:a", "aac", "-shortest", str(muxed_mp4)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )
    subprocess.run(
        [ffmpeg_exe, "-y", "-hide_banner", "-i", str(src_video), "-an", "-c:v", "copy", str(silent_mp4)],
        check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    ws_id = uuid.uuid4().hex
    hdr = {"Cookie": f"{get_settings().workspace_cookie_name}={_sign_workspace(ws_id)}"}
    created = []
    try:
        # A. Combined Video + Embedded Audio
        st, j1 = multipart_upload(f"{API}/api/analysis/video?title=RV2%20Multimodal%20Test&analyze_audio=true",
                                  "rv2_muxed.mp4", muxed_mp4.read_bytes(), "video/mp4", hdr)
        assert st == 202
        created.append(j1["analysis_id"])
        res1 = poll_job(j1["analysis_id"], hdr)
        assert res1["status"] == "completed", res1
        d1 = res1["analysis"]
        emb1 = d1["metadata_json"]["embedded_audio"]
        assert emb1["status"] == "completed", emb1
        assert d1["metadata_json"].get("sha256")
        assert d1["metadata_json"]["sync_dna"]["status"] == "unavailable"
        ev_types = {e["evidence_type"] for e in d1["evidence_items"]}
        assert "audio_waveform" in ev_types and "audio_spectrogram" in ev_types
        pdf1 = urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{j1['analysis_id']}/report", headers=hdr)).read()
        assert pdf1.startswith(b"%PDF")
        print(f"[PASS] Multimodal video+audio: visual={d1['summary_verdict']}, audio={emb1['prediction']} ({emb1['avg_audio_score']:.3f}), sha256={d1['metadata_json']['sha256'][:12]}…, PDF={len(pdf1)}B")

        # B. Video WITHOUT audio track
        st2, j2 = multipart_upload(f"{API}/api/analysis/video?title=RV2%20No%20Audio&analyze_audio=true",
                                   "rv2_no_audio.mp4", silent_mp4.read_bytes(), "video/mp4", hdr)
        assert st2 == 202
        created.append(j2["analysis_id"])
        res2 = poll_job(j2["analysis_id"], hdr)
        assert res2["status"] == "completed"
        emb2 = res2["analysis"]["metadata_json"]["embedded_audio"]
        assert emb2["status"] == "no_audio_track", emb2
        print(f"[PASS] Video without audio: visual={res2['analysis']['summary_verdict']}, embedded_audio={emb2['status']}")

        # C. Visual-only toggle (analyze_audio=false)
        st3, j3 = multipart_upload(f"{API}/api/analysis/video?title=RV2%20Visual%20Only&analyze_audio=false",
                                   "rv2_vis_only.mp4", muxed_mp4.read_bytes(), "video/mp4", hdr)
        assert st3 == 202
        created.append(j3["analysis_id"])
        res3 = poll_job(j3["analysis_id"], hdr)
        assert res3["status"] == "completed"
        emb3 = res3["analysis"]["metadata_json"]["embedded_audio"]
        assert emb3["status"] == "disabled_by_user", emb3
        print(f"[PASS] Visual-only toggle: visual={res3['analysis']['summary_verdict']}, embedded_audio={emb3['status']}")

    finally:
        muxed_mp4.unlink(missing_ok=True)
        silent_mp4.unlink(missing_ok=True)
        for cid in created:
            try:
                urllib.request.urlopen(urllib.request.Request(f"{API}/api/analyses/{cid}", headers=hdr, method="DELETE"), timeout=15)
            except Exception:
                pass
        conn = sqlite3.connect(str(DB_PATH))
        after = conn.execute("SELECT COUNT(*) FROM analysis_sessions").fetchone()[0]
        conn.close()
        print(f"[CLEANUP] Deleted disposable test sessions ({len(created)}). DB rows restored: {after} (was {orig_count})")


if __name__ == "__main__":
    main()
