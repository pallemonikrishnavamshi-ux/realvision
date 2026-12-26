"""True OS Process RSS benchmark (Win32 GetProcessMemoryInfo) + SMOGY 1 FPS vs 2 FPS video check."""
import ctypes
from ctypes import wintypes
import json
import sqlite3
import time
from pathlib import Path
import sys

BASE = Path(r"C:\Users\P Krishnavamshi\.gemini\antigravity\scratch\TRUEPIXEL")
sys.path.insert(0, str(BASE / "backend"))


class PROCESS_MEMORY_COUNTERS_EX(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def get_rss_mb():
    try:
        kernel32 = ctypes.windll.kernel32
        psapi = ctypes.windll.psapi
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PROCESS_MEMORY_COUNTERS_EX), wintypes.DWORD]
        psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
        pmc = PROCESS_MEMORY_COUNTERS_EX()
        pmc.cb = ctypes.sizeof(pmc)
        ok = psapi.GetProcessMemoryInfo(kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        if not ok:
            return 0.0, 0.0
        return round(pmc.WorkingSetSize / (1024 * 1024), 1), round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        return 0.0, 0.0


def main():
    rss0, peak0 = get_rss_mb()
    print(f"Baseline process RSS: {rss0} MB (peak {peak0} MB)")

    from app.core.config import get_settings
    from app.ml.registry import model_registry
    from app.video.pipeline import inspect_video_metadata, sample_video_frames, aggregate_segments, classify_frame_category
    backend_name = get_settings().ai_gen_backend

    t_load = time.perf_counter()
    loaded = model_registry.load_ai_gen_model()
    load_s = round(time.perf_counter() - t_load, 2)
    rss1, peak1 = get_rss_mb()
    print(f"After loading AI-gen ({backend_name}): ok={loaded}, {load_s}s, RSS={rss1} MB (peak {peak1} MB)")

    # Locate video_tst_on_AR.mp4 in storage
    db_path = BASE / "backend" / "data" / "truepixel.db"
    conn = sqlite3.connect(str(db_path))
    row = conn.execute(
        "SELECT id, title, media_storage_key FROM analysis_sessions WHERE original_filename LIKE '%video_tst_on_AR%' ORDER BY created_at DESC LIMIT 1"
    ).fetchone()
    conn.close()

    results = {
        "backend": backend_name,
        "load_time_s": load_s,
        "rss_baseline_mb": rss0,
        "rss_after_ai_load_mb": rss1,
        "peak_after_ai_load_mb": peak1,
        "fps_comparison": {},
    }

    if row:
        vpath = BASE / "backend" / "data" / "storage" / row[2]
        vmeta = inspect_video_metadata(vpath)
        print(f"Benchmarking {row[1]} ({vmeta['duration_s']}s)...")
        for fps in (1.0, 2.0):
            t0 = time.perf_counter()
            frames = sample_video_frames(vpath, sample_fps=fps, max_frames=80)
            scores = []
            recs = []
            for idx, (ts, img) in enumerate(frames):
                ai_res, _, _ = model_registry.predict_ai_generated(img, with_heatmap=False, use_aspect_crops=False)
                sc = ai_res.get("result_data", {}).get("fake_probability")
                cat, ai_sc, df_sc = classify_frame_category(ai_res, {"status": "not_applicable", "result_data": {}})
                scores.append(sc)
                recs.append({
                    "index": idx, "timestamp_s": ts, "category": cat,
                    "ai_score": ai_sc, "df_score": df_sc,
                    "frame_key": None, "heatmap_key": None,
                })
            elapsed = round(time.perf_counter() - t0, 2)
            segs = aggregate_segments(recs, duration_s=float(vmeta["duration_s"]), step_s=1.0 / fps)
            ai_dur = round(sum(max(0.0, s["end_time_s"] - s["start_time_s"]) for s in segs if s["category"] == "ai_generated"), 2)
            inc_dur = round(sum(max(0.0, s["end_time_s"] - s["start_time_s"]) for s in segs if s["category"] == "inconclusive"), 2)
            rss_now, peak_now = get_rss_mb()
            results["fps_comparison"][f"{fps:.0f}_fps"] = {
                "frames": len(frames),
                "total_time_s": elapsed,
                "avg_ms_per_frame": round((elapsed * 1000) / max(len(frames), 1), 1),
                "flagged_duration_s": ai_dur,
                "inconclusive_duration_s": inc_dur,
                "segments": [{"start": s["start_time_s"], "end": s["end_time_s"], "cat": s["category"]} for s in segs],
                "rss_mb": rss_now,
                "peak_rss_mb": peak_now,
            }
            print(f"  {fps:.0f} FPS: {len(frames)} frames, {elapsed}s ({results['fps_comparison'][f'{fps:.0f}_fps']['avg_ms_per_frame']} ms/f), ai_dur={ai_dur}s, inc_dur={inc_dur}s, peak_RSS={peak_now} MB")

    # Measure RSS after also loading EfficientNet-B4 (sequential worst-case)
    t_df = time.perf_counter()
    df_ok = model_registry.load_deepfake_model()
    rss2, peak2 = get_rss_mb()
    results["deepfake_loaded"] = df_ok
    results["deepfake_load_time_s"] = round(time.perf_counter() - t_df, 2)
    results["rss_with_ai_and_df_mb"] = rss2
    results["peak_process_rss_mb"] = peak2
    print(f"After loading EfficientNet-B4: ok={df_ok}, RSS={rss2} MB (peak OS RSS={peak2} MB)")

    out_path = BASE / "evaluation" / "metrics" / "phase3_ram_and_fps_audit.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
