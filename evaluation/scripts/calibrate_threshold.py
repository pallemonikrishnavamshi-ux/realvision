"""
Scientific Threshold Calibration & Unbiased Held-Out Test Evaluation
for buildborderless/CommunityForensics-DeepfakeDet-ViT.

Strictly separates:
  - Validation subset (selects optimal decision threshold maximizing Youden's J = TPR - FPR)
  - Held-out Test subset (never seen during threshold selection; measures unbiased metrics)
  - Cross-dataset sanity check on dragonintelligence/CIFAKE-image-dataset (test split)
"""

import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.registry import _preprocess_community_forensics  # noqa: E402


def fetch_slice(dataset_id: str, split: str, real_idx: int, fake_idx: int, offsets: List[int], per_class: int) -> Tuple[List[Image.Image], List[int]]:
    info_url = f"https://datasets-server.huggingface.co/info?dataset={dataset_id}"
    with urllib.request.urlopen(urllib.request.Request(info_url, headers={"User-Agent": "tp-cal"}), timeout=20) as r:
        info = json.loads(r.read().decode())
    cfg = next(iter(info["dataset_info"].keys()))
    imgs, lbls = [], []
    rc = fc = 0
    for off in offsets:
        if rc >= per_class and fc >= per_class:
            break
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset_id}&config={cfg}&split={split}&offset={off}&length=100"
        )
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tp-cal"}), timeout=30) as r:
                rows = json.loads(r.read().decode()).get("rows", [])
        except Exception as e:
            print(f"  WARN {dataset_id}@{off}: {e}")
            continue
        for ro in rows:
            row = ro.get("row", {})
            lr = row.get("label")
            im = row.get("image")
            if not im or lr is None:
                continue
            if lr == real_idx and rc < per_class:
                y = 0
            elif lr == fake_idx and fc < per_class:
                y = 1
            else:
                continue
            src = im.get("src") if isinstance(im, dict) else None
            if not src:
                continue
            try:
                with urllib.request.urlopen(urllib.request.Request(src, headers={"User-Agent": "tp-cal"}), timeout=15) as ir:
                    pil = Image.open(io.BytesIO(ir.read())).convert("RGB")
                imgs.append(pil)
                lbls.append(y)
                if y == 0:
                    rc += 1
                else:
                    fc += 1
            except Exception:
                continue
            if rc >= per_class and fc >= per_class:
                break
    print(f"Fetched {dataset_id} ({split}): {len(imgs)} imgs (real={rc}, fake={fc})")
    return imgs, lbls


def eval_at(y_true: List[int], scores: List[float], thr: float) -> Dict:
    yp = [1 if s >= thr else 0 for s in scores]
    tn, fp, fn, tp = confusion_matrix(y_true, yp, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(thr), 4),
        "accuracy": round(float(accuracy_score(y_true, yp)), 4),
        "precision": round(float(precision_score(y_true, yp, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, yp, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, yp, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, scores)), 4) if len(set(y_true)) == 2 else None,
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "false_negative_rate": round(float(fn / (fn + tp)) if (fn + tp) else 0.0, 4),
        "confusion_matrix": {"labels": ["Real (0)", "AI / Fake (1)"], "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]]},
    }


def main() -> None:
    import torch
    from transformers import ViTForImageClassification

    settings = get_settings()
    model_id = settings.ai_gen_model_id
    cache_dir = str(Path(settings.model_weights_path))
    model = ViTForImageClassification.from_pretrained(model_id, cache_dir=cache_dir)
    model.eval()
    params = int(sum(p.numel() for p in model.parameters()))

    def score_all(imgs: List[Image.Image]) -> Tuple[List[float], List[float]]:
        sc, lats = [], []
        with torch.no_grad():
            for im in imgs:
                t0 = time.perf_counter()
                out = model(pixel_values=_preprocess_community_forensics(im))
                sc.append(float(torch.sigmoid(out.logits[0, 0]).item()))
                lats.append((time.perf_counter() - t0) * 1000.0)
        return sc, lats

    # Disjoint offsets on Hemg/AI-Generated-vs-Real-Images-Datasets (152,710 total; AiArtData=0, RealArt=1)
    print("\n[1] Fetching VALIDATION split (disjoint offsets)...")
    val_imgs, val_y = fetch_slice("Hemg/AI-Generated-vs-Real-Images-Datasets", "train", real_idx=1, fake_idx=0, offsets=[500, 140000], per_class=30)
    print("[2] Fetching HELD-OUT TEST split (disjoint offsets)...")
    test_imgs, test_y = fetch_slice("Hemg/AI-Generated-vs-Real-Images-Datasets", "train", real_idx=1, fake_idx=0, offsets=[1200, 145000], per_class=40)

    val_scores, _ = score_all(val_imgs)
    # Find optimal Youden's J threshold strictly on validation set
    fpr, tpr, thresholds = roc_curve(val_y, val_scores)
    best_idx = int(np.argmax(tpr - fpr))
    best_thr = float(np.clip(thresholds[best_idx], 0.01, 0.99))
    print(f"\nValidation ROC-AUC={roc_auc_score(val_y, val_scores):.4f} | Optimal Youden's J threshold={best_thr:.4f} (TPR={tpr[best_idx]:.3f}, FPR={fpr[best_idx]:.3f})")

    test_scores, test_lats = score_all(test_imgs)
    res_default = eval_at(test_y, test_scores, 0.50)
    res_cal = eval_at(test_y, test_scores, best_thr)
    print("\nHELD-OUT TEST @ default threshold=0.50:", res_default)
    print(f"HELD-OUT TEST @ calibrated threshold={best_thr:.4f}:", res_cal)

    # Cross-dataset check on CIFAKE test split (0=FAKE, 1=REAL — verify dynamically)
    print("\n[3] Cross-dataset check: dragonintelligence/CIFAKE-image-dataset (test split)...")
    cifake_info = json.loads(urllib.request.urlopen("https://datasets-server.huggingface.co/info?dataset=dragonintelligence/CIFAKE-image-dataset", timeout=15).read().decode())
    cf_cfg = next(iter(cifake_info["dataset_info"].keys()))
    cf_labels = cifake_info["dataset_info"][cf_cfg]["features"]["label"]["names"]
    cf_real = next(i for i, n in enumerate(cf_labels) if "real" in n.lower())
    cf_fake = next(i for i, n in enumerate(cf_labels) if "fake" in n.lower())
    print(f"  CIFAKE labels={cf_labels} (real={cf_real}, fake={cf_fake})")
    cf_imgs, cf_y = fetch_slice("dragonintelligence/CIFAKE-image-dataset", "test", real_idx=cf_real, fake_idx=cf_fake, offsets=[0, 15000], per_class=30)
    cf_scores, _ = score_all(cf_imgs)
    res_cifake_def = eval_at(cf_y, cf_scores, 0.50)
    res_cifake_cal = eval_at(cf_y, cf_scores, best_thr)
    print("CIFAKE TEST @ default 0.50:", res_cifake_def)
    print(f"CIFAKE TEST @ calibrated {best_thr:.4f}:", res_cifake_cal)

    out_dir = ROOT / "evaluation" / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "model_id": model_id,
        "parameter_count": params,
        "validation_set": {"dataset": "Hemg/AI-Generated-vs-Real-Images-Datasets", "offsets": [500, 140000], "n": len(val_y)},
        "optimal_threshold_youden": round(best_thr, 4),
        "held_out_test": {
            "dataset": "Hemg/AI-Generated-vs-Real-Images-Datasets",
            "offsets": [1200, 145000],
            "n": len(test_y),
            "avg_latency_ms": round(float(np.mean(test_lats)), 2),
            "default_0_50": res_default,
            "calibrated": res_cal,
        },
        "cross_dataset_cifake": {
            "dataset": "dragonintelligence/CIFAKE-image-dataset",
            "split": "test",
            "n": len(cf_y),
            "default_0_50": res_cifake_def,
            "calibrated": res_cifake_cal,
        },
    }
    (out_dir / "threshold_calibration.json").write_text(json.dumps(cal_report, indent=2), encoding="utf-8")
    print(f"\nSaved calibration & cross-dataset report to {out_dir / 'threshold_calibration.json'}")


if __name__ == "__main__":
    main()
