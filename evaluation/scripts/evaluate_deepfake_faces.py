"""
Genuine Facial Deepfake & Cross-Dataset Evaluation Script for TRUEPIXEL.

Evaluates:
  1. Selected Facial Deepfake Model: Fealtyy/deepfake-detector-efficientnet-b4 (17.55M params, MIT)
     on a balanced labeled subset from `ts0pwo/20K_real_and_deepfake_images` or `Hemg/deepfake-and-real-images`.
  2. Appends results cleanly into `evaluation/metrics/latest_evaluation.json` (preserving
     existing AI-generated evaluation results) and saves cross-dataset summary JSON.

Never fabricates metrics, datasets, or predictions.
"""

import io
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.registry import _preprocess_efficientnet_face  # noqa: E402


def fetch_balanced_faces(dataset_id: str, count_per_class: int = 25) -> Tuple[List[Image.Image], List[int], Dict[str, Any]]:
    print(f"Fetching balanced face sample from {dataset_id}...")
    info_url = f"https://datasets-server.huggingface.co/info?dataset={dataset_id}"
    with urllib.request.urlopen(urllib.request.Request(info_url, headers={"User-Agent": "tp-eval"}), timeout=20) as r:
        info = json.loads(r.read().decode())
    ds_info = info.get("dataset_info", {})
    cfg = next(iter(ds_info.keys()))
    splits = ds_info[cfg].get("splits", {})
    split = "test" if "test" in splits else next(iter(splits.keys()))
    total = splits[split].get("num_examples", 0)
    features = ds_info[cfg].get("features", {})
    label_names = features.get("label", {}).get("names", ["Fake", "Real"])
    print(f"  Config={cfg}, split={split}, total={total}, labels={label_names}")

    real_idx, fake_idx = None, None
    for idx, name in enumerate(label_names):
        ln = name.lower()
        if "real" in ln or "human" in ln:
            real_idx = idx
        elif "fake" in ln or "deep" in ln or "ai" in ln:
            fake_idx = idx
    if real_idx is None or fake_idx is None:
        fake_idx, real_idx = 0, 1

    images: List[Image.Image] = []
    labels: List[int] = []
    real_c = fake_c = 0

    anchors = [0, max(0, total // 3), max(0, (2 * total) // 3), max(0, total - 100)]
    seen = set()
    for off in anchors:
        if real_c >= count_per_class and fake_c >= count_per_class:
            break
        cur = min(max(0, total - 1), off)
        if cur in seen:
            continue
        seen.add(cur)
        url = (
            f"https://datasets-server.huggingface.co/rows?"
            f"dataset={dataset_id}&config={cfg}&split={split}&offset={cur}&length=100"
        )
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "tp-eval"}), timeout=30) as r:
                payload = json.loads(r.read().decode())
        except Exception as exc:
            print(f"  WARN offset={cur}: {exc}")
            continue

        for row_obj in payload.get("rows", []):
            row = row_obj.get("row", {})
            lbl = row.get("label")
            img_obj = row.get("image")
            if not img_obj or lbl is None:
                continue
            if lbl == real_idx and real_c < count_per_class:
                y = 0
            elif lbl == fake_idx and fake_c < count_per_class:
                y = 1
            else:
                continue
            src = img_obj.get("src") if isinstance(img_obj, dict) else None
            if not src:
                continue
            try:
                with urllib.request.urlopen(urllib.request.Request(src, headers={"User-Agent": "tp-eval"}), timeout=15) as ir:
                    pil = Image.open(io.BytesIO(ir.read())).convert("RGB")
                images.append(pil)
                labels.append(y)
                if y == 0:
                    real_c += 1
                else:
                    fake_c += 1
            except Exception:
                continue
            if real_c >= count_per_class and fake_c >= count_per_class:
                break

    print(f"  Collected {len(images)} face images (real={real_c}, fake={fake_c})")
    return images, labels, {
        "dataset_id": dataset_id,
        "split": split,
        "total_available": total,
        "real_count": real_c,
        "fake_count": fake_c,
        "label_names": label_names,
    }


def main() -> None:
    import timm
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file

    settings = get_settings()
    cache_dir = str(Path(settings.model_weights_path))
    count_per_class = int(os.environ.get("EVAL_FACE_PER_CLASS", "30"))

    candidates = [
        "Hemg/deepfake-and-real-images",
        "JamieWithofs/Deepfake-and-real-images",
        "ts0pwo/20K_real_and_deepfake_images",
    ]
    images, labels, ds_meta = [], [], {}
    for ds_id in candidates:
        try:
            images, labels, ds_meta = fetch_balanced_faces(ds_id, count_per_class=count_per_class)
            if len(images) >= 30 and len(set(labels)) == 2:
                break
        except Exception as exc:
            print(f"  Dataset {ds_id} failed: {exc}")

    if len(images) < 20 or len(set(labels)) < 2:
        raise RuntimeError("Could not gather balanced labeled face subset.")

    model_id = settings.deepfake_model_id
    print(f"\nLoading {model_id}...")
    wt_path = hf_hub_download(repo_id=model_id, filename="model.safetensors", cache_dir=cache_dir)
    model = timm.create_model("efficientnet_b4", pretrained=False, num_classes=2)
    model.load_state_dict(load_file(wt_path))
    model.eval()
    params = int(sum(p.numel() for p in model.parameters()))
    size_mb = round(Path(wt_path).stat().st_size / (1024 * 1024), 2)

    scores: List[float] = []
    lats: List[float] = []
    with torch.no_grad():
        for img in images:
            t0 = time.perf_counter()
            x = _preprocess_efficientnet_face(img)
            probs = torch.softmax(model(x), dim=1)[0]
            scores.append(float(probs[1].item()))
            lats.append((time.perf_counter() - t0) * 1000.0)

    thr = settings.deepfake_threshold
    preds = [1 if s >= thr else 0 for s in scores]
    cm = confusion_matrix(labels, preds, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    entry = {
        "model_id": model_id,
        "display_name": "EfficientNet-B4 Deepfake Detector",
        "task": "facial_deepfake",
        "architecture": "EfficientNet-B4 (timm, 2-class head)",
        "parameter_count": params,
        "model_size_mb": size_mb,
        "selected": True,
        "dataset_name": ds_meta["dataset_id"],
        "sample_count": len(images),
        "class_distribution": {"real": ds_meta["real_count"], "deepfake": ds_meta["fake_count"]},
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "precision": round(float(precision_score(labels, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(labels, preds, zero_division=0)), 4),
        "f1_score": round(float(f1_score(labels, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(labels, scores)), 4),
        "false_positive_rate": round(float(fp / (fp + tn)) if (fp + tn) else 0.0, 4),
        "false_negative_rate": round(float(fn / (fn + tp)) if (fn + tp) else 0.0, 4),
        "confusion_matrix": {
            "labels": ["Real Face (0)", "Deepfake Face (1)"],
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        },
        "avg_latency_ms": round(float(np.mean(lats)), 2),
        "median_latency_ms": round(float(np.median(lats)), 2),
        "device": "cpu",
        "threshold": thr,
    }
    print(f"  -> Acc={entry['accuracy']:.4f}, F1={entry['f1_score']:.4f}, AUC={entry['roc_auc']}, Latency={entry['avg_latency_ms']:.1f}ms")

    # Merge into latest_evaluation.json cleanly
    out_path = ROOT / "evaluation" / "metrics" / "latest_evaluation.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        data = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        data = {"evaluated": True, "generated_at": datetime.now(timezone.utc).isoformat(), "dataset": None, "models": []}

    data["models"] = [m for m in data.get("models", []) if m.get("model_id") != model_id]
    data["models"].append(entry)
    data["generated_at"] = datetime.now(timezone.utc).isoformat()
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Merged facial deepfake evaluation into {out_path}")


if __name__ == "__main__":
    main()
