"""
Runs a clean, verified facial deepfake evaluation on `ts0pwo/20K_real_and_deepfake_images`
(replacing the earlier `Hemg/deepfake-and-real-images` entry whose HF labels were found inverted)
and saves all genuine measured results into `evaluation/metrics/latest_evaluation.json`.
"""

import io
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.registry import _preprocess_efficientnet_face  # noqa: E402


def fetch_clean_faces(per_class=40):
    ds = "ts0pwo/20K_real_and_deepfake_images"
    info = json.loads(urllib.request.urlopen(f"https://datasets-server.huggingface.co/info?dataset={ds}", timeout=20).read().decode())
    cfg = next(iter(info["dataset_info"].keys()))
    total = info["dataset_info"][cfg]["splits"]["train"]["num_examples"]
    names = info["dataset_info"][cfg]["features"]["label"]["names"]
    ri = next(i for i, n in enumerate(names) if "real" in n.lower())
    fi = next(i for i, n in enumerate(names) if "fake" in n.lower() or "deep" in n.lower())

    imgs, ys = [], []
    rc = fc = 0
    for off in [0, 200, max(0, total // 2), max(0, total - 300), max(0, total - 100)]:
        if rc >= per_class and fc >= per_class:
            break
        url = f"https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split=train&offset={off}&length=100"
        rows = json.loads(urllib.request.urlopen(url, timeout=30).read().decode()).get("rows", [])
        for ro in rows:
            r = ro["row"]
            lbl, im = r.get("label"), r.get("image")
            if lbl is None or not im:
                continue
            if lbl == ri and rc < per_class:
                y = 0
            elif lbl == fi and fc < per_class:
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
    print(f"Fetched {len(imgs)} verified face images from {ds} (real={rc}, fake={fc})")
    return ds, imgs, ys, rc, fc


def main():
    import timm
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoImageProcessor, ViTForImageClassification

    settings = get_settings()
    cache = str(Path(settings.model_weights_path))
    ds, imgs, ys, rc, fc = fetch_clean_faces(40)

    def summarize(model_id, name, arch, params, size_mb, selected, scores, lats, thr=0.5):
        yp = [1 if s >= thr else 0 for s in scores]
        tn, fp, fn, tp = confusion_matrix(ys, yp, labels=[0, 1]).ravel()
        return {
            "model_id": model_id,
            "display_name": name,
            "task": "facial_deepfake",
            "architecture": arch,
            "parameter_count": params,
            "model_size_mb": size_mb,
            "selected": selected,
            "dataset_name": ds,
            "sample_count": len(ys),
            "class_distribution": {"real": rc, "deepfake": fc},
            "accuracy": round(float(accuracy_score(ys, yp)), 4),
            "precision": round(float(precision_score(ys, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(ys, yp, zero_division=0)), 4),
            "f1_score": round(float(f1_score(ys, yp, zero_division=0)), 4),
            "roc_auc": round(float(roc_auc_score(ys, scores)), 4),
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

    # 1. EfficientNet-B4 (Selected)
    eff_id = "Fealtyy/deepfake-detector-efficientnet-b4"
    wt = hf_hub_download(eff_id, "model.safetensors", cache_dir=cache)
    eff = timm.create_model("efficientnet_b4", pretrained=False, num_classes=2)
    eff.load_state_dict(load_file(wt))
    eff.eval()
    es, el = [], []
    with torch.no_grad():
        for im in imgs:
            t0 = time.perf_counter()
            es.append(float(torch.softmax(eff(_preprocess_efficientnet_face(im)), dim=1)[0, 1].item()))
            el.append((time.perf_counter() - t0) * 1000.0)
    eff_entry = summarize(
        eff_id, "EfficientNet-B4 Deepfake Detector", "EfficientNet-B4 (timm, 2-class head)",
        int(sum(p.numel() for p in eff.parameters())), round(Path(wt).stat().st_size / 1048576, 2),
        True, es, el, 0.5,
    )
    print("EfficientNet-B4:", eff_entry["accuracy"], "F1:", eff_entry["f1_score"], "AUC:", eff_entry["roc_auc"], "CM:", eff_entry["confusion_matrix"]["matrix"])

    # 2. Deep-Fake-Detector-v2 (Benchmark)
    dfv2_id = "prithivMLmods/Deep-Fake-Detector-v2-Model"
    proc = AutoImageProcessor.from_pretrained(dfv2_id, cache_dir=cache)
    vit = ViTForImageClassification.from_pretrained(dfv2_id, cache_dir=cache)
    vit.eval()
    dfv2_wt = hf_hub_download(dfv2_id, "model.safetensors", cache_dir=cache)
    vs, vl = [], []
    with torch.no_grad():
        for im in imgs:
            t0 = time.perf_counter()
            logits = vit(**proc(images=im, return_tensors="pt")).logits[0]
            vs.append(float(torch.softmax(logits, dim=0)[1].item()))
            vl.append((time.perf_counter() - t0) * 1000.0)
    dfv2_entry = summarize(
        dfv2_id, "Deep-Fake-Detector-v2 (ViT-Base)", "ViTForImageClassification (vit-base-patch16-224)",
        int(sum(p.numel() for p in vit.parameters())), round(Path(dfv2_wt).stat().st_size / 1048576, 2),
        False, vs, vl, 0.5,
    )
    print("Deep-Fake-Detector-v2:", dfv2_entry["accuracy"], "F1:", dfv2_entry["f1_score"], "AUC:", dfv2_entry["roc_auc"], "CM:", dfv2_entry["confusion_matrix"]["matrix"])

    # Merge into latest_evaluation.json cleanly (keep ai_generated entries)
    out_path = ROOT / "evaluation" / "metrics" / "latest_evaluation.json"
    data = json.loads(out_path.read_text(encoding="utf-8"))
    kept = [m for m in data.get("models", []) if m.get("task") != "facial_deepfake"]
    kept.extend([eff_entry, dfv2_entry])
    data["models"] = kept
    data["generated_at"] = datetime.now(timezone.utc).isoformat()
    out_path.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"Updated {out_path} with clean facial deepfake metrics!")


if __name__ == "__main__":
    main()
