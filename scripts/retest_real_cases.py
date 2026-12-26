"""
Re-runs the ACTUAL upgraded TRUEPIXEL production pipeline on:
  1. test_2.jpeg (diagnostic regression case — AI-inserted person on real background)
  2. OpenART_Shortfilm_1.mov (diagnostic regression case — AI-generated short film)
Measures real before-vs-after outputs, latency, and approximate peak RAM (RSS).
Does NOT modify or delete the original saved database records.
"""

import json
import os
import sys
import time
import tracemalloc
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.forensics.ela import compute_ela  # noqa: E402
from app.forensics.exif import extract_exif  # noqa: E402
from app.forensics.explain import build_image_explanation  # noqa: E402
from app.forensics.fft import compute_fft  # noqa: E402
from app.forensics.noise import compute_noise_consistency  # noqa: E402
from app.ml.registry import model_registry  # noqa: E402
from app.video.pipeline import (  # noqa: E402
    aggregate_segments,
    classify_frame_category,
    detect_scene_boundaries,
    inspect_video_metadata,
    sample_video_frames,
)

TEST2 = ROOT / "backend/data/storage/83f7158906974ba59212927048043307/0c3e113fe16743e09bb525710259659e/8d911d4531fc4fa6bc5a2a3d95a6cd13.jpeg"
VID = ROOT / "backend/data/storage/83f7158906974ba59212927048043307/4b0cda33c7f9486280ac16ec0461d5ef/0fbaf08f835a432d876ed06e31e36e7e.mov"


def main():
    settings = get_settings()
    tracemalloc.start()

    print("=== [1] RETESTING test_2.jpeg (UPGRADED PIPELINE) ===")
    t0 = time.perf_counter()
    raw = Image.open(TEST2)
    exif_stats, _ = extract_exif(raw, TEST2.stat().st_size)
    img = ImageOps.exif_transpose(raw).convert("RGB")
    ai_res, _, _ = model_registry.predict_ai_generated(img, with_heatmap=True, use_aspect_crops=False)
    reg_bytes, reg_stats = model_registry.run_regional_and_person_analysis(img)
    df_res, _, _ = model_registry.predict_facial_deepfake(img, with_heatmap=True)
    _, ela_stats, _ = compute_ela(img)
    _, fft_stats, _ = compute_fft(img)
    _, noise_stats, _ = compute_noise_consistency(img)
    expl = build_image_explanation(ai_res, df_res, ela_stats, fft_stats, exif_stats, noise_stats, reg_stats)
    img_elapsed = time.perf_counter() - t0

    print(f"Elapsed (incl. lazy loads): {img_elapsed:.2f}s")
    print(f"Global AI result: pred={ai_res['prediction']} | ensemble={ai_res['result_data']['fake_probability']:.4f} | CF={ai_res['result_data']['cf_fake_probability']:.4f} | dima806={ai_res['result_data']['dima806_fake_probability']} | thr={ai_res['threshold']}")
    print(f"Regional: tiles={reg_stats['tiles_analyzed']} persons={reg_stats['persons_located']} flagged={reg_stats['flagged_region_count']} peak={reg_stats['max_region_label']} ({reg_stats['max_region_score']}) map_bytes={len(reg_bytes) if reg_bytes else 0}")
    for r in reg_stats["regions"]:
        print(f"  - {r['label']:15s} ({r['kind']:12s}) bbox={r['bbox']} ens={r['score']:.4f} cf={r['cf_score']:.4f} d8={r['dima806_score']}")
    print(f"Facial deepfake: status={df_res['status']} pred={df_res['prediction']} detector={df_res['result_data'].get('face_detector')} faces={df_res['result_data'].get('faces_detected')} fake_prob={df_res['result_data'].get('fake_probability')}")
    print(f"Final verdict: {expl['verdict']} | {expl['headline']}")

    print("\n=== [2] RETESTING OpenART_Shortfilm_1.mov (UPGRADED PIPELINE) ===")
    vt0 = time.perf_counter()
    vmeta = inspect_video_metadata(VID)
    frames = sample_video_frames(VID, sample_fps=settings.video_sample_fps, max_frames=60)
    scenes = detect_scene_boundaries(frames, threshold=settings.video_scene_change_threshold)
    recs = []
    ai_scores = []
    for idx, (ts, fimg) in enumerate(frames):
        ar, _, _ = model_registry.predict_ai_generated(fimg, with_heatmap=False, use_aspect_crops=settings.video_use_aspect_crops)
        dr, _, _ = model_registry.predict_facial_deepfake(fimg, with_heatmap=False)
        cat, a_sc, d_sc = classify_frame_category(ar, dr)
        if a_sc is not None:
            ai_scores.append(a_sc)
        recs.append({"timestamp_s": ts, "category": cat, "ai_score": a_sc, "df_score": d_sc, "frame_key": None, "heatmap_key": None})

    step_s = 1.0 / max(0.1, settings.video_sample_fps)
    segs = aggregate_segments(recs, duration_s=vmeta["duration_s"], step_s=step_s)
    susp_dur = sum(s["end_time_s"] - s["start_time_s"] for s in segs if s["category"] in ("ai_generated", "facial_manipulation"))
    inc_dur = sum(s["end_time_s"] - s["start_time_s"] for s in segs if s["category"] == "inconclusive")
    no_dur = sum(s["end_time_s"] - s["start_time_s"] for s in segs if s["category"] == "no_anomaly")
    flagged_frames = sum(1 for r in recs if r["category"] in ("ai_generated", "facial_manipulation"))
    inc_frames = sum(1 for r in recs if r["category"] == "inconclusive")
    faces_frames = sum(1 for r in recs if r["df_score"] is not None)
    vid_elapsed = time.perf_counter() - vt0

    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    # Check exact Windows process working set if psutil available
    rss_mb = None
    try:
        import ctypes
        from ctypes import wintypes
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD), ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        ctypes.windll.psapi.GetProcessMemoryInfo(ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        rss_mb = round(pmc.PeakWorkingSetSize / (1024 * 1024), 1)
    except Exception:
        pass

    print(f"Elapsed: {vid_elapsed:.2f}s | Peak Python alloc: {peak_mem / 1048576:.1f} MB | Peak OS RSS: {rss_mb} MB")
    print(f"Analyzed: {len(frames)} frames | Scenes: {len(scenes)} | Faces found: {faces_frames}/{len(frames)}")
    print(f"Flagged frames: {flagged_frames}/{len(frames)} ({flagged_frames/len(frames)*100:.1f}%) | Inconclusive frames: {inc_frames}/{len(frames)}")
    print(f"Est. Flagged Duration: {susp_dur:.2f}s / {vmeta['duration_s']:.2f}s ({susp_dur/vmeta['duration_s']*100:.2f}%)")
    print(f"Est. Inconclusive Duration: {inc_dur:.2f}s | No Anomaly Duration: {no_dur:.2f}s")
    print(f"AI Score avg={np.mean(ai_scores):.4f} | median={np.median(ai_scores):.4f} | peak={np.max(ai_scores):.4f}")
    print("Suspicious intervals:")
    for s in segs:
        if s["category"] in ("ai_generated", "facial_manipulation", "inconclusive"):
            print(f"  {s['start_time_s']:5.2f}s - {s['end_time_s']:5.2f}s | {s['category']:20s} | frames={s['frame_count']} | avg_ai={s['avg_ai_score']}")

    out = {
        "test_2_jpeg": {
            "global_result": ai_res,
            "regional_stats": reg_stats,
            "facial_result": df_res,
            "explanation": expl,
            "elapsed_s": round(img_elapsed, 2),
        },
        "openart_shortfilm_1_mov": {
            "duration_s": vmeta["duration_s"],
            "analyzed_frames": len(frames),
            "scene_count": len(scenes),
            "faces_found_frames": faces_frames,
            "flagged_frames": flagged_frames,
            "inconclusive_frames": inc_frames,
            "flagged_duration_s": round(susp_dur, 2),
            "flagged_duration_pct": round(susp_dur / vmeta["duration_s"] * 100.0, 2),
            "inconclusive_duration_s": round(inc_dur, 2),
            "no_anomaly_duration_s": round(no_dur, 2),
            "avg_ai_score": round(float(np.mean(ai_scores)), 4),
            "peak_ai_score": round(float(np.max(ai_scores)), 4),
            "elapsed_s": round(vid_elapsed, 2),
            "peak_os_rss_mb": rss_mb,
            "segments": segs,
        },
    }
    out_p = ROOT / "evaluation/metrics/retest_real_cases_v2.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved full before/after retest artifact to {out_p}")


if __name__ == "__main__":
    main()
