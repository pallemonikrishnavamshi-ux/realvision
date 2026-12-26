"""
Cross-Dataset Validation of the 50/50 Ensemble (CommunityForensics + dima806)
at the validation-picked threshold=0.40 on:
  1. dragonintelligence/CIFAKE-image-dataset (test split, n=60)
  2. ts0pwo/20K_real_and_deepfake_images (real vs deepfake faces, n=40)
Ensures we NEVER deploy an ensemble that over-triggers on unseen domains!
"""

import io
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.registry import _preprocess_community_forensics  # noqa: E402


def fetch_ds(ds_id, split, real_kw, fake_kw, offsets, per_class):
    info = json.loads(urllib.request.urlopen(f"https://datasets-server.huggingface.co/info?dataset={ds_id}", timeout=20).read().decode())
    cfg = next(iter(info["dataset_info"].keys()))
    names = info["dataset_info"][cfg]["features"]["label"]["names"]
    ri = next(i for i, n in enumerate(names) if real_kw in n.lower())
    fi = next(i for i, n in enumerate(names) if fake_kw in n.lower())
    imgs, ys = [], []
    rc = fc = 0
    for off in offsets:
        if rc >= per_class and fc >= per_class:
            break
        url = f"https://datasets-server.huggingface.co/rows?dataset={ds_id}&config={cfg}&split={split}&offset={off}&length=100"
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
                imgs.append(Image.open(io.BytesIO(urllib.request.urlopen(im["src"], timeout=15).read())).convert("RGB"))
                ys.append(y)
                rc += (y == 0)
                fc += (y == 1)
            except Exception:
                continue
            if rc >= per_class and fc >= per_class:
                break
    return imgs, ys


def main():
    import torch
    from transformers import AutoImageProcessor, ViTForImageClassification

    settings = get_settings()
    cache = str(Path(settings.model_weights_path))
    cf = ViTForImageClassification.from_pretrained(settings.ai_gen_model_id, cache_dir=cache); cf.eval()
    dima_id = "dima806/ai_vs_real_image_detection"
    dima_proc = AutoImageProcessor.from_pretrained(dima_id, cache_dir=cache)
    dima = ViTForImageClassification.from_pretrained(dima_id, cache_dir=cache); dima.eval()

    def eval_ds(name, imgs, ys):
        cfs, dms = [], []
        with torch.no_grad():
            for im in imgs:
                cfs.append(float(torch.sigmoid(cf(pixel_values=_preprocess_community_forensics(im)).logits[0, 0]).item()))
                dms.append(float(torch.softmax(dima(**dima_proc(images=im, return_tensors="pt")).logits[0], dim=0)[1].item()))
        ens = [0.5 * a + 0.5 * b for a, b in zip(cfs, dms)]
        print(f"\n=== CROSS-DATASET: {name} (n={len(ys)}) ===")
        for label, sc, thr in [("CF @ 0.50", cfs, 0.50), ("dima806 @ 0.50", dms, 0.50), ("Ensemble 50/50 @ 0.40", ens, 0.40), ("Ensemble 50/50 @ 0.50", ens, 0.50)]:
            yp = [1 if s >= thr else 0 for s in sc]
            tn, fp, fn, tp = confusion_matrix(ys, yp, labels=[0, 1]).ravel()
            print(f"  {label:24s} | Acc={accuracy_score(ys,yp):.3f} Bal={balanced_accuracy_score(ys,yp):.3f} P={precision_score(ys,yp,zero_division=0):.3f} R={recall_score(ys,yp,zero_division=0):.3f} F1={f1_score(ys,yp,zero_division=0):.3f} AUC={roc_auc_score(ys,sc):.4f} FPR={fp/(fp+tn):.3f} CM=[[{tn},{fp}],[{fn},{tp}]]")

    cf_imgs, cf_y = fetch_ds("dragonintelligence/CIFAKE-image-dataset", "test", "real", "fake", [0, 15000], 30)
    eval_ds("CIFAKE Test (32x32 upscaled)", cf_imgs, cf_y)

    face_imgs, face_y = fetch_ds("ts0pwo/20K_real_and_deepfake_images", "train", "real", "fake", [0, 17000], 20)
    eval_ds("20K Real & Deepfake Faces", face_imgs, face_y)


if __name__ == "__main__":
    main()
