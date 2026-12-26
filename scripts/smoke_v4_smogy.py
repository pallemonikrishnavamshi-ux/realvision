"""Final v4.0-smogy end-to-end smoke test (real attribution + video + peak memory)."""

import json
import sys
import time
import tracemalloc
from pathlib import Path

from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.registry import model_registry  # noqa: E402
from app.video.pipeline import (  # noqa: E402
    aggregate_segments,
    classify_frame_category,
    detect_scene_boundaries,
    inspect_video_metadata,
    sample_video_frames,
)

STORAGE = ROOT / "backend/data/storage"
AR_VID = STORAGE / "83f7158906974ba59212927048043307/ef80a63ec1c74983bea4b68e3be4a4e6/827467fe1dd54f268abdb950a6f510e4.mp4"
KRISHNA = STORAGE / "83f7158906974ba59212927048043307/a01a27b164d94757b0d25749d4398049/ccd29890659349e488056caf5fe90fd2.jpeg"
TRAFFIC = STORAGE / "83f7158906974ba59212927048043307/a708503185ad4d81b465413a29e86414/03f7ecd626d74907acbbc8edea9ac44e.jpg"
CHECKING = STORAGE / "83f7158906974ba59212927048043307/728c99199d04461bb1fe91e6f7555960/3e2b7115b8d14336898042c7a144b99e.png"


def main() -> None:
    s = get_settings()
    print(f"Active AI backend: {s.ai_gen_backend} | scene_thr={s.video_scene_change_threshold} | aspect_crops={s.video_use_aspect_crops}")
    tracemalloc.start()

    for label, p in [("krishnabrid.jpeg", KRISHNA), ("traffic_image_1.jpg", TRAFFIC), ("checking.png", CHECKING)]:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        res, hm, ov = model_registry.predict_ai_generated(img, with_heatmap=True)
        print(f"IMG {label:20s}: pred={res['prediction']:22s} score={res['result_data']['fake_probability']*100:5.2f}% lat={res['inference_duration_ms']:.0f}ms swin_hm={len(hm) if hm else 0}B")

    t0 = time.perf_counter()
    vmeta = inspect_video_metadata(AR_VID)
    frames = sample_video_frames(AR_VID, sample_fps=1.0, max_frames=30)
    scenes = detect_scene_boundaries(frames, threshold=s.video_scene_change_threshold)
    recs = []
    for ts, fimg in frames:
        ar, _, _ = model_registry.predict_ai_generated(fimg, with_heatmap=False, use_aspect_crops=s.video_use_aspect_crops)
        dr, _, _ = model_registry.predict_facial_deepfake(fimg, with_heatmap=False)
        cat, a_sc, d_sc = classify_frame_category(ar, dr)
        recs.append({"timestamp_s": ts, "category": cat, "ai_score": a_sc, "df_score": d_sc, "frame_key": None, "heatmap_key": None})
    segs = aggregate_segments(recs, duration_s=vmeta["duration_s"], step_s=1.0)
    dt = time.perf_counter() - t0
    _, peak_py = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    print(f"\nVIDEO video_tst_on_AR.mp4: {len(frames)} frames in {dt:.2f}s | scenes={len(scenes)} (at {scenes}) | peak_python_alloc={peak_py/1048576:.1f} MB")
    for sg in segs:
        print(f"  {sg['start_time_s']:5.2f}s - {sg['end_time_s']:5.2f}s | {sg['category']:15s} | frames={sg['frame_count']} | avg_ai={sg['avg_ai_score']}")

    out_p = ROOT / "evaluation/metrics/v4_smogy_regression.json"
    out_p.write_text(json.dumps({
        "backend": s.ai_gen_backend,
        "model_id": s.smogy_model_id,
        "scene_threshold": s.video_scene_change_threshold,
        "video_elapsed_s": round(dt, 2),
        "peak_python_alloc_mb": round(peak_py / 1048576, 1),
        "scenes": scenes,
        "segments": segs,
    }, indent=2), encoding="utf-8")
    print(f"Saved {out_p}")


if __name__ == "__main__":
    main()
