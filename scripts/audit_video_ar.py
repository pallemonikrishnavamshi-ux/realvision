"""
Exact Timestamp-by-Timestamp Comparison on `video_tst_on_AR.mp4` (and all other
real diagnostic files in DB storage) across:
  A. SMOGY Swin-Base (official AutoImageProcessor, full-frame & crops)
  B. CommunityForensics ViT-Small (center & 3-crop top2)
  C. dima806 ViT-Base (raw & Platt-calibrated)
  D. Existing V3 Calibrated Ensemble (0.5 * CF_cal + 0.5 * dima_cal)
Also checks HSV scene histogram distances (why 9 scenes were flagged in 12.533s!).
"""

import hashlib
import io
import json
import math
import sqlite3
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.regional import build_aspect_preserving_crops  # noqa: E402
from app.ml.registry import _preprocess_community_forensics  # noqa: E402
from app.video.pipeline import inspect_video_metadata, sample_video_frames  # noqa: E402


def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, x))))


def main() -> None:
    db = ROOT / "backend/data/truepixel.db"
    storage = ROOT / "backend/data/storage"
    cal = json.loads((ROOT / "backend/app/ml/calibration.json").read_text(encoding="utf-8"))

    conn = sqlite3.connect(str(db))
    conn.row_factory = sqlite3.Row
    sessions = [dict(r) for r in conn.execute("SELECT * FROM analysis_sessions ORDER BY created_at DESC")]
    conn.close()

    from transformers import AutoImageProcessor, AutoModelForImageClassification, ViTForImageClassification
    settings = get_settings()
    cache = str(Path(settings.model_weights_path))

    cf = ViTForImageClassification.from_pretrained("buildborderless/CommunityForensics-DeepfakeDet-ViT", cache_dir=cache); cf.eval()
    dm_p = AutoImageProcessor.from_pretrained("dima806/ai_vs_real_image_detection", cache_dir=cache)
    dm = ViTForImageClassification.from_pretrained("dima806/ai_vs_real_image_detection", cache_dir=cache); dm.eval()
    sm_p = AutoImageProcessor.from_pretrained("Smogy/SMOGY-Ai-images-detector", cache_dir=cache)
    sm = AutoModelForImageClassification.from_pretrained("Smogy/SMOGY-Ai-images-detector", cache_dir=cache); sm.eval()
    sm_fake_idx = next(int(k) for k, v in sm.config.id2label.items() if "artificial" in str(v).lower())
    print(f"Verified label indices -> dima806: 1 (FAKE) | SMOGY: {sm_fake_idx} ({sm.config.id2label})")

    def score_frame(img: Image.Image):
        # CF center & 3-crop top2
        l_ctr = float(cf(pixel_values=_preprocess_community_forensics(img)).logits[0, 0].item())
        p_ctr = _sigmoid(l_ctr)
        crops = build_aspect_preserving_crops(img)
        c_logits = [float(cf(pixel_values=_preprocess_community_forensics(c)).logits[0, 0].item()) for _, _, c in crops]
        top2_l = sum(sorted(c_logits, reverse=True)[:2]) / min(2, len(c_logits))
        p_top2 = _sigmoid(top2_l)
        cf_cal_ctr = _sigmoid(cal["cf"]["coef"] * l_ctr + cal["cf"]["intercept"])
        cf_cal_top2 = _sigmoid(cal["cf"]["coef"] * top2_l + cal["cf"]["intercept"])

        # dima806
        lg_d = dm(**dm_p(images=img, return_tensors="pt")).logits[0]
        ld = float((lg_d[1] - lg_d[0]).item())
        pd = float(torch.softmax(lg_d, dim=0)[1].item())
        dm_cal = _sigmoid(cal["dima806"]["coef"] * ld + cal["dima806"]["intercept"])

        # V3 ensemble (top2 CF + dima806)
        v3_cal = 0.5 * cf_cal_top2 + 0.5 * dm_cal
        v3_cal_full = 0.5 * cf_cal_ctr + 0.5 * dm_cal

        # SMOGY full-frame + crops
        t0 = time.perf_counter()
        lg_s = sm(**sm_p(images=img, return_tensors="pt")).logits[0]
        sm_ms = (time.perf_counter() - t0) * 1000.0
        ps_full = float(torch.softmax(lg_s, dim=0)[sm_fake_idx].item())
        ps_crops = [float(torch.softmax(sm(**sm_p(images=c, return_tensors="pt")).logits[0], dim=0)[sm_fake_idx].item()) for _, _, c in crops]

        return {
            "cf_ctr": round(p_ctr, 4), "cf_top2": round(p_top2, 4), "cf_cal_ctr": round(cf_cal_ctr, 4),
            "dima_raw": round(pd, 4), "dima_cal": round(dm_cal, 4),
            "v3_cal_top2": round(v3_cal, 4), "v3_cal_full": round(v3_cal_full, 4),
            "smogy_full": round(ps_full, 4), "smogy_crop_max": round(max(ps_crops), 4),
            "smogy_ms": round(sm_ms, 1),
        }

    # Find video_tst_on_AR.mp4 specifically
    out: dict = {"videos": {}, "images": {}}
    with torch.no_grad():
        for s in sessions:
            fn = s["original_filename"]
            p = storage / s["media_storage_key"]
            if not p.exists():
                continue
            sha = hashlib.sha256(p.read_bytes()).hexdigest()

            if s["media_type"] == "video" and ("video_tst_on_ar" in fn.lower() or "gemini_generated" in fn.lower()):
                vmeta = inspect_video_metadata(p)
                frames = sample_video_frames(p, sample_fps=1.0, max_frames=30)
                print(f"\n=== VIDEO: {fn} (sha256={sha[:16]}..., dur={vmeta['duration_s']}s, res={vmeta['width']}x{vmeta['height']}, n={len(frames)}) ===")
                print(" t(s) | HSV | CF_ctr | CF_top2 | dima_raw | dima_cal | V3_cal | SMOGY_full | SMOGY_cmax")
                print("-" * 92)
                prev_hist = None
                f_rows = []
                for ts, fimg in frames:
                    small = np.asarray(fimg.convert("RGB").resize((160, 90)))
                    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
                    hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
                    cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
                    dist = 0.0 if prev_hist is None else float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)) * 100.0
                    prev_hist = hist
                    sc = score_frame(fimg)
                    sc["t"] = ts
                    sc["hsv_dist"] = round(dist, 2)
                    f_rows.append(sc)
                    print(f"{ts:5.1f} | {dist:4.1f}| {sc['cf_ctr']*100:5.1f}% | {sc['cf_top2']*100:6.1f}% | {sc['dima_raw']*100:7.1f}% | {sc['dima_cal']*100:7.1f}% | {sc['v3_cal_top2']*100:5.1f}% | {sc['smogy_full']*100:9.1f}% | {sc['smogy_crop_max']*100:9.1f}%")
                scenes_28 = sum(1 for r in f_rows if r["t"] == f_rows[0]["t"] or r["hsv_dist"] >= 28.0)
                scenes_45 = sum(1 for r in f_rows if r["t"] == f_rows[0]["t"] or r["hsv_dist"] >= 45.0)
                scenes_60 = sum(1 for r in f_rows if r["t"] == f_rows[0]["t"] or r["hsv_dist"] >= 60.0)
                print(f"Scene counts: @28={scenes_28} | @45={scenes_45} | @60={scenes_60}")
                out["videos"][fn] = {"sha256": sha, "meta": vmeta, "scenes": {"@28": scenes_28, "@45": scenes_45, "@60": scenes_60}, "frames": f_rows}

            elif s["media_type"] == "image":
                im = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
                sc = score_frame(im)
                sc["sha256"] = sha
                sc["size"] = list(im.size)
                out["images"][fn] = sc
                print(f"\nIMG {fn:28s} (sha={sha[:12]}..., {im.size}): CF={sc['cf_ctr']*100:5.1f}% | dima={sc['dima_raw']*100:5.1f}% | V3_cal={sc['v3_cal_full']*100:5.1f}% | SMOGY={sc['smogy_full']*100:5.1f}%")

    # Save exact diagnostic artifact
    out_p = ROOT / "evaluation/metrics/video_ar_full_comparison.json"
    out_p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved {out_p}")


if __name__ == "__main__":
    main()
