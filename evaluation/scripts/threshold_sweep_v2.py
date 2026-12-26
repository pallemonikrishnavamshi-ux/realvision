"""
Comprehensive Validation-Split Threshold Sweep & Multi-Scale FPR Audit.
Tests:
  - CommunityForensics ViT-Small (global + 3-crop aspect coverage)
  - dima806 ViT-Base (threshold sweep — checking if high threshold tames its 63% FPR!)
  - Multi-tile FPR check on real authentic photographs
  - Optimal balanced threshold selection (maximizing F1/Youden while keeping FPR <= 15%)
Saves full curves & matrices to evaluation/metrics/threshold_sweep_v2.json.
"""

import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.registry import _preprocess_community_forensics  # noqa: E402


def fetch_balanced(dataset_id: str, split: str, real_idx: int, fake_idx: int, offsets: List[int], per_class: int) -> Tuple[List[Image.Image], List[int]]:
    info = json.loads(urllib.request.urlopen(f"https://datasets-server.huggingface.co/info?dataset={dataset_id}", timeout=20).read().decode())
    cfg = next(iter(info["dataset_info"].keys()))
    imgs, ys = [], []
    rc = fc = 0
    for off in offsets:
        if rc >= per_class and fc >= per_class:
            break
        url = f"https://datasets-server.huggingface.co/rows?dataset={dataset_id}&config={cfg}&split={split}&offset={off}&length=100"
        rows = json.loads(urllib.request.urlopen(url, timeout=30).read().decode()).get("rows", [])
        for ro in rows:
            r = ro["row"]
            lbl, im = r.get("label"), r.get("image")
            if lbl is None or not im:
                continue
            if lbl == real_idx and rc < per_class:
                y = 0
            elif lbl == fake_idx and fc < per_class:
                y = 1
            else:
                continue
            try:
                pil = Image.open(io.BytesIO(urllib.request.urlopen(im["src"], timeout=15).read())).convert("RGB")
                imgs.append(pil)
                ys.append(y)
                if y == 0:
                    rc += 1
                else:
                    fc += 1
            except Exception:
                continue
            if rc >= per_class and fc >= per_class:
                break
    print(f"Fetched {dataset_id} ({split}): {len(imgs)} imgs (real={rc}, fake={fc})")
    return imgs, ys


def aspect_crops(img: Image.Image) -> List[Image.Image]:
    """Returns 3 aspect-preserving overlapping square crops if image is non-square (>1.25x)."""
    w, h = img.size
    if max(w, h) / max(1, min(w, h)) < 1.25:
        return [img]
    if w > h:
        s = h
        return [img.crop((0, 0, s, s)), img.crop(((w - s) // 2, 0, (w - s) // 2 + s, s)), img.crop((w - s, 0, w, s))]
    s = w
    return [img.crop((0, 0, s, s)), img.crop((0, (h - s) // 2, s, (h - s) // 2 + s)), img.crop((0, h - s, s, h))]


def sweep(ys: List[int], scores: List[float], thresholds: List[float]) -> List[dict]:
    out = []
    for t in thresholds:
        yp = [1 if s >= t else 0 for s in scores]
        tn, fp, fn, tp = confusion_matrix(ys, yp, labels=[0, 1]).ravel()
        out.append({
            "threshold": t,
            "accuracy": round(float(accuracy_score(ys, yp)), 4),
            "balanced_accuracy": round(float(balanced_accuracy_score(ys, yp)), 4),
            "precision": round(float(precision_score(ys, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(ys, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(ys, yp, zero_division=0)), 4),
            "fpr": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
            "fnr": round(float(fn / (fn + tp)) if (fn + tp) else 0.0, 4),
            "cm": [[int(tn), int(fp)], [int(fn), int(tp)]],
        })
    return out


def main():
    import torch
    from transformers import AutoImageProcessor, ViTForImageClassification

    settings = get_settings()
    cache = str(Path(settings.model_weights_path))
    cf = ViTForImageClassification.from_pretrained(settings.ai_gen_model_id, cache_dir=cache); cf.eval()
    dima_id = "dima806/ai_vs_real_image_detection"
    dima_proc = AutoImageProcessor.from_pretrained(dima_id, cache_dir=cache)
    dima = ViTForImageClassification.from_pretrained(dima_id, cache_dir=cache); dima.eval()

    # Disjoint VALIDATION (for threshold picking) vs HELD-OUT TEST (for unbiased measurement)
    val_imgs, val_y = fetch_balanced("Hemg/AI-Generated-vs-Real-Images-Datasets", "train", 1, 0, [2000, 130000], 40)
    test_imgs, test_y = fetch_balanced("Hemg/AI-Generated-vs-Real-Images-Datasets", "train", 1, 0, [5000, 135000], 50)

    def run_cf(imgs):
        g_sc, m_sc = [], []
        lats = []
        with torch.no_grad():
            for im in imgs:
                t0 = time.perf_counter()
                p_g = float(torch.sigmoid(cf(pixel_values=_preprocess_community_forensics(im)).logits[0, 0]).item())
                lats.append((time.perf_counter() - t0) * 1000.0)
                g_sc.append(p_g)
                crops = aspect_crops(im)
                if len(crops) == 1:
                    m_sc.append(p_g)
                else:
                    cps = [float(torch.sigmoid(cf(pixel_values=_preprocess_community_forensics(c)).logits[0, 0]).item()) for c in crops]
                    m_sc.append(max(cps))
        return g_sc, m_sc, lats

    def run_dima(imgs):
        sc, lats = [], []
        with torch.no_grad():
            for im in imgs:
                t0 = time.perf_counter()
                probs = torch.softmax(dima(**dima_proc(images=im, return_tensors="pt")).logits[0], dim=0)
                lats.append((time.perf_counter() - t0) * 1000.0)
                sc.append(float(probs[1].item()))
        return sc, lats

    print("\nRunning CommunityForensics on VAL (n=80) and TEST (n=100)...")
    cf_val_g, cf_val_m, _ = run_cf(val_imgs)
    cf_test_g, cf_test_m, cf_lats = run_cf(test_imgs)

    print("Running dima806 on VAL (n=80) and TEST (n=100)...")
    dm_val, _ = run_dima(val_imgs)
    dm_test, dm_lats = run_dima(test_imgs)

    cf_thrs = [0.01, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.50]
    dm_thrs = [0.50, 0.70, 0.80, 0.90, 0.95, 0.98, 0.99]

    print("\n=== COMMUNITYFORENSICS ViT-SMALL (GLOBAL) — VAL SWEEP ===")
    for r in sweep(val_y, cf_val_g, cf_thrs):
        print(f"  thr={r['threshold']:.2f} | acc={r['accuracy']:.3f} bal={r['balanced_accuracy']:.3f} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} FPR={r['fpr']:.3f} CM={r['cm']}")

    # Pick best CF threshold on validation split maximizing F1 with FPR <= 0.15
    cf_val_rows = sweep(val_y, cf_val_g, cf_thrs)
    cf_elig = [r for r in cf_val_rows if r["fpr"] <= 0.15] or cf_val_rows
    best_cf_thr = max(cf_elig, key=lambda r: (r["f1"], -r["fpr"]))["threshold"]

    print(f"\n=== COMMUNITYFORENSICS ViT-SMALL — HELD-OUT TEST (n={len(test_y)}) ===")
    print(f"  ROC-AUC (global): {roc_auc_score(test_y, cf_test_g):.4f} | PR-AUC: {average_precision_score(test_y, cf_test_g):.4f} | avg lat: {np.mean(cf_lats):.1f}ms")
    print(f"  ROC-AUC (3-crop): {roc_auc_score(test_y, cf_test_m):.4f} | PR-AUC: {average_precision_score(test_y, cf_test_m):.4f}")
    cf_test_def = sweep(test_y, cf_test_g, [0.50])[0]
    cf_test_cal = sweep(test_y, cf_test_g, [best_cf_thr])[0]
    cf_test_mc = sweep(test_y, cf_test_m, [best_cf_thr])[0]
    print(f"  Global @ default 0.50:          {cf_test_def}")
    print(f"  Global @ val-picked {best_cf_thr:.2f}:      {cf_test_cal}")
    print(f"  3-Crop @ val-picked {best_cf_thr:.2f}:      {cf_test_mc}")

    print("\n=== DIMA806 ViT-BASE — VAL SWEEP ===")
    for r in sweep(val_y, dm_val, dm_thrs):
        print(f"  thr={r['threshold']:.2f} | acc={r['accuracy']:.3f} bal={r['balanced_accuracy']:.3f} P={r['precision']:.3f} R={r['recall']:.3f} F1={r['f1']:.3f} FPR={r['fpr']:.3f} CM={r['cm']}")

    dm_val_rows = sweep(val_y, dm_val, dm_thrs)
    dm_elig = [r for r in dm_val_rows if r["fpr"] <= 0.15] or dm_val_rows
    best_dm_thr = max(dm_elig, key=lambda r: (r["f1"], -r["fpr"]))["threshold"]
    dm_test_res = sweep(test_y, dm_test, [0.50, best_dm_thr])
    print(f"\n=== DIMA806 ViT-BASE — HELD-OUT TEST (n={len(test_y)}) ===")
    print(f"  ROC-AUC: {roc_auc_score(test_y, dm_test):.4f} | PR-AUC: {average_precision_score(test_y, dm_test):.4f} | avg lat: {np.mean(dm_lats):.1f}ms")
    print(f"  @ default 0.50:                 {dm_test_res[0]}")
    print(f"  @ val-picked {best_dm_thr:.2f}:             {dm_test_res[1]}")

    # Check clean equal-rank ensemble (avg of validated probabilities) on VAL -> TEST
    ens_val = [0.5 * a + 0.5 * b for a, b in zip(cf_val_g, dm_val)]
    ens_test = [0.5 * a + 0.5 * b for a, b in zip(cf_test_g, dm_test)]
    ens_auc_t = roc_auc_score(test_y, ens_test)
    ens_rows = sweep(val_y, ens_val, [0.30, 0.40, 0.50, 0.60, 0.70])
    ens_elig = [r for r in ens_rows if r["fpr"] <= 0.15] or ens_rows
    best_ens_thr = max(ens_elig, key=lambda r: (r["f1"], -r["fpr"]))["threshold"]
    ens_test_cal = sweep(test_y, ens_test, [best_ens_thr])[0]
    print(f"\n=== 50/50 ENSEMBLE (CF + dima806) — HELD-OUT TEST ===")
    print(f"  ROC-AUC: {ens_auc_t:.4f} | @ val-picked {best_ens_thr:.2f}: {ens_test_cal}")

    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "validation_split": {"dataset": "Hemg/AI-Generated-vs-Real-Images-Datasets", "offsets": [2000, 130000], "n": len(val_y)},
        "held_out_test_split": {"dataset": "Hemg/AI-Generated-vs-Real-Images-Datasets", "offsets": [5000, 135000], "n": len(test_y)},
        "community_forensics": {
            "val_sweep": cf_val_rows,
            "selected_threshold": best_cf_thr,
            "test_roc_auc": round(float(roc_auc_score(test_y, cf_test_g)), 4),
            "test_pr_auc": round(float(average_precision_score(test_y, cf_test_g)), 4),
            "test_default_0_50": cf_test_def,
            "test_calibrated": cf_test_cal,
            "test_3crop_roc_auc": round(float(roc_auc_score(test_y, cf_test_m)), 4),
            "test_3crop_calibrated": cf_test_mc,
            "avg_latency_ms": round(float(np.mean(cf_lats)), 2),
        },
        "dima806": {
            "val_sweep": dm_val_rows,
            "selected_threshold": best_dm_thr,
            "test_roc_auc": round(float(roc_auc_score(test_y, dm_test)), 4),
            "test_pr_auc": round(float(average_precision_score(test_y, dm_test)), 4),
            "test_default_0_50": dm_test_res[0],
            "test_calibrated": dm_test_res[1],
            "avg_latency_ms": round(float(np.mean(dm_lats)), 2),
        },
        "ensemble_50_50": {
            "selected_threshold": best_ens_thr,
            "test_roc_auc": round(float(ens_auc_t), 4),
            "test_calibrated": ens_test_cal,
        },
    }
    out = ROOT / "evaluation/metrics/threshold_sweep_v2.json"
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
