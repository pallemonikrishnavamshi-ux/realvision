"""Test 1 FPS vs 2 FPS vs 3 FPS on video_tst_on_AR.mp4 with SMOGY V4 + true Win32 OS RSS."""
import ctypes
from ctypes import wintypes
import json
import sqlite3
import sys
import time
from pathlib import Path

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL")
sys.path.insert(0, str(BASE / "backend"))


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_rss_mb():
    k, p = ctypes.windll.kernel32, ctypes.windll.psapi
    k.GetCurrentProcess.restype = wintypes.HANDLE
    p.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
    p.GetProcessMemoryInfo.restype = wintypes.BOOL
    pmc = PROCESS_MEMORY_COUNTERS_EX()
    pmc.cb = ctypes.sizeof(pmc)
    if not p.GetProcessMemoryInfo(k.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb):
        return 0.0, 0.0
    return round(pmc.WorkingSetSize / (1024 * 1024), 1), round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)


def main():
    from app.ml.registry import model_registry
    from app.video.pipeline import inspect_video_metadata, sample_video_frames, aggregate_segments, classify_frame_category

    model_registry.load_ai_gen_model()
    conn = sqlite3.connect(str(BASE / "backend" / "data" / "truepixel.db"))
    row = conn.execute(
        "SELECT media_storage_key FROM analysis_sessions WHERE original_filename LIKE '%video_tst_on_AR%' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    conn.close()
    vpath = BASE / "backend" / "data" / "storage" / row[0]
    vmeta = inspect_video_metadata(vpath)

    out_path = BASE / "evaluation" / "metrics" / "phase3_ram_and_fps_audit.json"
    audit = json.loads(out_path.read_text(encoding="utf-8"))

    # Add 3 FPS comparison (1 & 2 FPS already measured)
    fps = 3.0
    t0 = time.perf_counter()
    frames = sample_video_frames(vpath, sample_fps=fps, max_frames=120)
    recs = []
    for idx, (ts, img) in enumerate(frames):
        ai_res, _, _ = model_registry.predict_ai_generated(img, with_heatmap=False, use_aspect_crops=False)
        cat, ai_sc, df_sc = classify_frame_category(ai_res, {"status": "not_applicable", "result_data": {}})
        recs.append({"index": idx, "timestamp_s": ts, "category": cat, "ai_score": ai_sc, "df_score": df_sc, "frame_key": None, "heatmap_key": None})
    elapsed = round(time.perf_counter() - t0, 2)
    segs = aggregate_segments(recs, duration_s=float(vmeta["duration_s"]), step_s=1.0 / fps)
    ai_dur = round(sum(max(0.0, s["end_time_s"] - s["start_time_s"]) for s in segs if s["category"] == "ai_generated"), 2)
    inc_dur = round(sum(max(0.0, s["end_time_s"] - s["start_time_s"]) for s in segs if s["category"] == "inconclusive"), 2)
    rss_now, peak_now = get_rss_mb()
    audit.setdefault("fps_comparison", {})["3_fps"] = {
        "frames": len(frames),
        "total_time_s": elapsed,
        "avg_ms_per_frame": round((elapsed * 1000) / max(len(frames), 1), 1),
        "flagged_duration_s": ai_dur,
        "inconclusive_duration_s": inc_dur,
        "segments": [{"start": s["start_time_s"], "end": s["end_time_s"], "cat": s["category"]} for s in segs],
        "rss_mb": rss_now,
        "peak_rss_mb": peak_now,
    }
    out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"3 FPS: {len(frames)} frames, {elapsed}s ({audit['fps_comparison']['3_fps']['avg_ms_per_frame']} ms/f), ai_dur={ai_dur}s, inc_dur={inc_dur}s, peak_RSS={peak_now} MB")
    print(f"  segs={audit['fps_comparison']['3_fps']['segments']}")


if __name__ == "__main__":
    main()
