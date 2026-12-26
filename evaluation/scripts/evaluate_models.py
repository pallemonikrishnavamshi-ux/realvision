"""
Genuine Model Evaluation & Comparison Script for TRUEPIXEL.

Downloads a small, balanced, labeled held-out subset from public Hugging Face
datasets and evaluates TRUEPIXEL's selected models (plus an optional baseline)
under consistent CPU inference conditions.

Measures:
  - Accuracy, Precision, Recall, F1-score, ROC-AUC
  - False-Positive Rate (FPR), False-Negative Rate (FNR)
  - Confusion matrix
  - Exact live parameter count & model weight size on disk
  - Average & median CPU inference latency per image

Saves machine-readable output to: evaluation/metrics/latest_evaluation.json
NEVER fabricates or hardcodes metrics.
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

# Ensure backend package is importable
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.registry import (  # noqa: E402
    _preprocess_community_forensics,
    _preprocess_efficientnet_face,
)


def fetch_hf_parquet_rows(dataset_id: str, split: str = "test", count_per_class: int = 50) -> Tuple[List[Image.Image], List[int], Dict[str, Any]]:
    """
    Fetches balanced rows from a Hugging Face dataset via the public datasets-server API
    (no giant dataset download required!).
    Returns (images, labels [0=real, 1=fake], meta).
    """
    print(f"Fetching balanced sample from Hugging Face dataset: {dataset_id} (split={split})...")
    images: List[Image.Image] = []
    labels: List[int] = []
    real_count = 0
    fake_count = 0

    # Inspect label names via /info
    info_url = f"https://datasets-server.huggingface.co/info?dataset={dataset_id}"
    req_i = urllib.request.Request(info_url, headers={"User-Agent": "truepixel-eval"})
    with urllib.request.urlopen(req_i, timeout=20) as r:
        info = json.loads(r.read().decode())
    ds_info = info.get("dataset_info", {})
    cfg_name = next(iter(ds_info.keys()))
    features = ds_info[cfg_name].get("features", {})
    splits_info = ds_info[cfg_name].get("splits", {})
    actual_split = split if split in splits_info else next(iter(splits_info.keys()))
    total_available = splits_info.get(actual_split, {}).get("num_examples", 0)

    label_feat = features.get("label", {})
    label_names = label_feat.get("names", ["REAL", "FAKE"])
    print(f"  Config={cfg_name}, split={actual_split}, available={total_available}, labels={label_names}")

    # Determine which index corresponds to fake vs real
    fake_idx = None
    real_idx = None
    for idx, name in enumerate(label_names):
        ln = name.lower()
        if any(k in ln for k in ("fake", "ai", "synth", "deepfake", "artificial")):
            fake_idx = idx
        elif any(k in ln for k in ("real", "human", "authentic")):
            real_idx = idx
    if fake_idx is None or real_idx is None:
        real_idx, fake_idx = 0, 1

    # Query balanced slices using /filter or offset scanning
    # CIFAKE / AI-vs-Real often sort by class, so sample from beginning AND end!
    offsets = [0, max(0, total_available // 4), max(0, total_available // 2), max(0, total_available - 200)]
    if total_available < 400:
        offsets = list(range(0, total_available, 50))

    seen_offsets = set()
    for off in offsets:
        if real_count >= count_per_class and fake_count >= count_per_class:
            break
        batch_len = 100
        # Walk up to 200 rows from this anchor to collect balanced examples
        for sub in (0, 100):
            cur = min(max(0, total_available - 1), off + sub)
            if cur in seen_offsets:
                continue
            seen_offsets.add(cur)
            url = (
                f"https://datasets-server.huggingface.co/rows?"
                f"dataset={dataset_id}&config={cfg_name}&split={actual_split}&offset={cur}&length={batch_len}"
            )
            try:
                req = urllib.request.Request(url, headers={"User-Agent": "truepixel-eval"})
                with urllib.request.urlopen(req, timeout=30) as r:
                    payload = json.loads(r.read().decode())
            except Exception as exc:
                print(f"  WARN offset={cur}: {exc}")
                continue

            for row_obj in payload.get("rows", []):
                row = row_obj.get("row", {})
                lbl_raw = row.get("label")
                img_obj = row.get("image")
                if not img_obj or lbl_raw is None:
                    continue
                if lbl_raw == real_idx and real_count < count_per_class:
                    y = 0
                elif lbl_raw == fake_idx and fake_count < count_per_class:
                    y = 1
                else:
                    continue

                img_src = img_obj.get("src") if isinstance(img_obj, dict) else None
                if not img_src:
                    continue
                try:
                    ireq = urllib.request.Request(img_src, headers={"User-Agent": "truepixel-eval"})
                    with urllib.request.urlopen(ireq, timeout=15) as ir:
                        pil = Image.open(io.BytesIO(ir.read())).convert("RGB")
                    images.append(pil)
                    labels.append(y)
                    if y == 0:
                        real_count += 1
                    else:
                        fake_count += 1
                except Exception:
                    continue
                if real_count >= count_per_class and fake_count >= count_per_class:
                    break

    meta = {
        "dataset_id": dataset_id,
        "config": cfg_name,
        "split": actual_split,
        "total_available": total_available,
        "label_names": label_names,
        "real_count": real_count,
        "fake_count": fake_count,
    }
    print(f"  Collected {len(images)} images (real={real_count}, fake={fake_count})")
    return images, labels, meta


def compute_metrics(
    y_true: List[int],
    y_scores: List[float],
    latencies_ms: List[float],
    threshold: float = 0.5,
) -> Dict[str, Any]:
    y_pred = [1 if s >= threshold else 0 for s in y_scores]
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    auc = None
    if len(set(y_true)) == 2:
        auc = round(float(roc_auc_score(y_true, y_scores)), 4)

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": auc,
        "false_positive_rate": round(fpr, 4),
        "false_negative_rate": round(fnr, 4),
        "confusion_matrix": {
            "labels": ["Real (0)", "AI / Fake (1)"],
            "matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        },
        "avg_latency_ms": round(float(np.mean(latencies_ms)), 2),
        "median_latency_ms": round(float(np.median(latencies_ms)), 2),
    }


def _file_size_mb(path: str) -> float | None:
    try:
        return round(Path(path).stat().st_size / (1024 * 1024), 2)
    except Exception:
        return None


def main() -> None:
    import torch
    from huggingface_hub import hf_hub_download
    from transformers import AutoImageProcessor, ViTForImageClassification

    settings = get_settings()
    cache_dir = str(Path(settings.model_weights_path))
    out_dir = Path(ROOT / "evaluation" / "metrics")
    out_dir.mkdir(parents=True, exist_ok=True)

    count_per_class = int(os.environ.get("EVAL_PER_CLASS", "40"))
    # Use a real-vs-AI web-resolution dataset (Parveshiiii/AI-vs-Real or Hemg/AI-Generated-vs-Real-Images-Datasets)
    # because 32x32 CIFAKE images heavily disadvantage 384px detectors; let's verify first and fall back cleanly.
    candidates = [
        ("Parveshiiii/AI-vs-Real", "train"),
        ("Hemg/AI-Generated-vs-Real-Images-Datasets", "train"),
        ("dragonintelligence/CIFAKE-image-dataset", "test"),
    ]
    images, labels, ds_meta = [], [], {}
    for ds_id, sp in candidates:
        try:
            images, labels, ds_meta = fetch_hf_parquet_rows(ds_id, split=sp, count_per_class=count_per_class)
            if len(images) >= 40 and len(set(labels)) == 2:
                break
        except Exception as exc:
            print(f"  Dataset {ds_id} failed: {exc}")

    if len(images) < 20 or len(set(labels)) < 2:
        raise RuntimeError("Could not gather a balanced labeled evaluation subset.")

    evaluated_models: List[Dict[str, Any]] = []

    # 1. Selected Production Model: CommunityForensics ViT-Small
    print("\n[1/2] Evaluating buildborderless/CommunityForensics-DeepfakeDet-ViT...")
    cf_id = settings.ai_gen_model_id
    cf_model = ViTForImageClassification.from_pretrained(cf_id, cache_dir=cache_dir)
    cf_model.eval()
    cf_params = int(sum(p.numel() for p in cf_model.parameters()))
    cf_wt = hf_hub_download(repo_id=cf_id, filename="model.safetensors", cache_dir=cache_dir)

    cf_scores: List[float] = []
    cf_lats: List[float] = []
    with torch.no_grad():
        for img in images:
            t0 = time.perf_counter()
            x = _preprocess_community_forensics(img)
            out = cf_model(pixel_values=x)
            prob = float(torch.sigmoid(out.logits[0, 0]).item())
            cf_lats.append((time.perf_counter() - t0) * 1000.0)
            cf_scores.append(prob)

    cf_metrics = compute_metrics(labels, cf_scores, cf_lats, threshold=settings.ai_gen_threshold)
    evaluated_models.append(
        {
            "model_id": cf_id,
            "display_name": "CommunityForensics ViT-Small",
            "task": "ai_generated",
            "architecture": "ViTForImageClassification (vit_small_patch16_384)",
            "parameter_count": cf_params,
            "model_size_mb": _file_size_mb(cf_wt),
            "selected": True,
            "dataset_name": ds_meta["dataset_id"],
            "sample_count": len(images),
            "class_distribution": {"real": ds_meta["real_count"], "ai_fake": ds_meta["fake_count"]},
            "device": "cpu",
            "threshold": settings.ai_gen_threshold,
            **cf_metrics,
        }
    )
    print(f"  -> Acc={cf_metrics['accuracy']:.4f}, F1={cf_metrics['f1_score']:.4f}, AUC={cf_metrics['roc_auc']}, Latency={cf_metrics['avg_latency_ms']:.1f}ms")

    # 2. Optional Comparison Benchmark: dima806/ai_vs_real_image_detection (ViT-Base)
    run_comparison = os.environ.get("EVAL_INCLUDE_COMPARISON", "1") == "1"
    if run_comparison:
        comp_id = "dima806/ai_vs_real_image_detection"
        print(f"\n[2/2] Evaluating benchmark candidate: {comp_id}...")
        try:
            comp_proc = AutoImageProcessor.from_pretrained(comp_id, cache_dir=cache_dir)
            comp_model = ViTForImageClassification.from_pretrained(comp_id, cache_dir=cache_dir)
            comp_model.eval()
            comp_params = int(sum(p.numel() for p in comp_model.parameters()))
            comp_wt = hf_hub_download(repo_id=comp_id, filename="model.safetensors", cache_dir=cache_dir)
            id2label = comp_model.config.id2label or {}
            fake_class_idx = 1
            for k, v in id2label.items():
                if "fake" in str(v).lower() or "ai" in str(v).lower():
                    fake_class_idx = int(k)

            comp_scores: List[float] = []
            comp_lats: List[float] = []
            with torch.no_grad():
                for img in images:
                    t0 = time.perf_counter()
                    inp = comp_proc(images=img, return_tensors="pt")
                    logits = comp_model(**inp).logits[0]
                    probs = torch.softmax(logits, dim=0)
                    comp_scores.append(float(probs[fake_class_idx].item()))
                    comp_lats.append((time.perf_counter() - t0) * 1000.0)

            comp_metrics = compute_metrics(labels, comp_scores, comp_lats, threshold=0.5)
            evaluated_models.append(
                {
                    "model_id": comp_id,
                    "display_name": "ViT-Base AI-vs-Real (dima806)",
                    "task": "ai_generated",
                    "architecture": "ViTForImageClassification (vit-base-patch16-224)",
                    "parameter_count": comp_params,
                    "model_size_mb": _file_size_mb(comp_wt),
                    "selected": False,
                    "dataset_name": ds_meta["dataset_id"],
                    "sample_count": len(images),
                    "class_distribution": {"real": ds_meta["real_count"], "ai_fake": ds_meta["fake_count"]},
                    "device": "cpu",
                    "threshold": 0.5,
                    **comp_metrics,
                }
            )
            print(f"  -> Acc={comp_metrics['accuracy']:.4f}, F1={comp_metrics['f1_score']:.4f}, AUC={comp_metrics['roc_auc']}, Latency={comp_metrics['avg_latency_ms']:.1f}ms")
        except Exception as exc:
            print(f"  WARN comparison model failed: {exc}")

    # Save genuine artifact
    payload = {
        "evaluated": True,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": ds_meta["dataset_id"],
            "source": f"https://huggingface.co/datasets/{ds_meta['dataset_id']}",
            "license": "See dataset card on Hugging Face",
            "split": f"{ds_meta['split']} (balanced sample)",
            "total_samples": len(images),
            "class_distribution": {"real": ds_meta["real_count"], "ai_fake": ds_meta["fake_count"]},
            "notes": (
                "Small balanced CPU evaluation subset sampled via Hugging Face datasets-server API. "
                "Reflects out-of-sample performance on this subset; larger multi-generator benchmarks "
                "are recommended before high-stakes deployment."
            ),
        },
        "models": evaluated_models,
    }

    out_path = out_dir / "latest_evaluation.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved genuine evaluation artifact to: {out_path}")


if __name__ == "__main__":
    main()
