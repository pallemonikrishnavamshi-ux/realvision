"""
Compare facial deepfake candidate models on the same balanced held-out face set:
  1. Fealtyy/deepfake-detector-efficientnet-b4 (17.55M params, MIT, CNN + Grad-CAM)
  2. prithivMLmods/Deep-Fake-Detector-v2-Model (85.80M params, Apache-2.0, ViT-Base)
"""

import io
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.registry import _preprocess_efficientnet_face  # noqa: E402


def fetch_faces(per_class=30):
    ds = "Hemg/deepfake-and-real-images"
    info = json.loads(urllib.request.urlopen(f"https://datasets-server.huggingface.co/info?dataset={ds}", timeout=20).read().decode())
    cfg = next(iter(info["dataset_info"].keys()))
    total = info["dataset_info"][cfg]["splits"]["train"]["num_examples"]
    labels_names = info["dataset_info"][cfg]["features"]["label"]["names"]
    real_i = next(i for i, n in enumerate(labels_names) if "real" in n.lower())
    fake_i = next(i for i, n in enumerate(labels_names) if "fake" in n.lower())

    imgs, ys = [], []
    rc = fc = 0
    for off in [1000, max(0, total - 2000)]:
        url = f"https://datasets-server.huggingface.co/rows?dataset={ds}&config={cfg}&split=train&offset={off}&length=100"
        rows = json.loads(urllib.request.urlopen(url, timeout=30).read().decode()).get("rows", [])
        for ro in rows:
            row = ro.get("row", {})
            lbl, im = row.get("label"), row.get("image")
            if not im or lbl is None:
                continue
            if lbl == real_i and rc < per_class:
                y = 0
            elif lbl == fake_i and fc < per_class:
                y = 1
            else:
                continue
            src = im.get("src") if isinstance(im, dict) else None
            if not src:
                continue
            try:
                pil = Image.open(io.BytesIO(urllib.request.urlopen(src, timeout=15).read())).convert("RGB")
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
    print(f"Fetched {len(imgs)} disjoint face images (real={rc}, fake={fc})")
    return imgs, ys


def main():
    import timm
    import torch
    from huggingface_hub import hf_hub_download
    from safetensors.torch import load_file
    from transformers import AutoImageProcessor, ViTForImageClassification

    settings = get_settings()
    cache = str(Path(settings.model_weights_path))
    imgs, ys = fetch_faces(30)

    # 1. EfficientNet-B4 (Fealtyy)
    wt = hf_hub_download("Fealtyy/deepfake-detector-efficientnet-b4", "model.safetensors", cache_dir=cache)
    eff = timm.create_model("efficientnet_b4", pretrained=False, num_classes=2)
    eff.load_state_dict(load_file(wt))
    eff.eval()
    es, el = [], []
    with torch.no_grad():
        for im in imgs:
            t0 = time.perf_counter()
            p = torch.softmax(eff(_preprocess_efficientnet_face(im)), dim=1)[0, 1].item()
            el.append((time.perf_counter() - t0) * 1000)
            es.append(p)
    tn, fp, fn, tp = confusion_matrix(ys, [1 if s >= 0.5 else 0 for s in es], labels=[0, 1]).ravel()
    print(f"EfficientNet-B4: Acc={accuracy_score(ys,[1 if s>=0.5 else 0 for s in es]):.4f} F1={f1_score(ys,[1 if s>=0.5 else 0 for s in es]):.4f} AUC={roc_auc_score(ys,es):.4f} lat={np.mean(el):.1f}ms CM=[[{tn},{fp}],[{fn},{tp}]]")

    # 2. prithivMLmods/Deep-Fake-Detector-v2-Model
    mid = "prithivMLmods/Deep-Fake-Detector-v2-Model"
    proc = AutoImageProcessor.from_pretrained(mid, cache_dir=cache)
    vit = ViTForImageClassification.from_pretrained(mid, cache_dir=cache)
    vit.eval()
    id2l = vit.config.id2label or {}
    fake_k = next(int(k) for k, v in id2l.items() if "fake" in str(v).lower() or "deep" in str(v).lower())
    vs, vl = [], []
    with torch.no_grad():
        for im in imgs:
            t0 = time.perf_counter()
            logits = vit(**proc(images=im, return_tensors="pt")).logits[0]
            p = torch.softmax(logits, dim=0)[fake_k].item()
            vl.append((time.perf_counter() - t0) * 1000)
            vs.append(p)
    tn, fp, fn, tp = confusion_matrix(ys, [1 if s >= 0.5 else 0 for s in vs], labels=[0, 1]).ravel()
    print(f"Deep-Fake-Detector-v2 (ViT-Base): Acc={accuracy_score(ys,[1 if s>=0.5 else 0 for s in vs]):.4f} F1={f1_score(ys,[1 if s>=0.5 else 0 for s in vs]):.4f} AUC={roc_auc_score(ys,vs):.4f} lat={np.mean(vl):.1f}ms CM=[[{tn},{fp}],[{fn},{tp}]]")


if __name__ == "__main__":
    main()
