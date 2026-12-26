"""Diagnostic audit script for test_2.jpeg and OpenART_Shortfilm_1.mov (zero hardcoding!)."""

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import get_settings  # noqa: E402
from app.ml.registry import _CLIP_MEAN, _CLIP_STD, _preprocess_community_forensics  # noqa: E402

TEST2 = ROOT / "backend/data/storage/83f7158906974ba59212927048043307/0c3e113fe16743e09bb525710259659e/8d911d4531fc4fa6bc5a2a3d95a6cd13.jpeg"
VID = ROOT / "backend/data/storage/83f7158906974ba59212927048043307/4b0cda33c7f9486280ac16ec0461d5ef/0fbaf08f835a432d876ed06e31e36e7e.mov"


def score_cf(model, pil_img: Image.Image) -> tuple[float, float]:
    with torch.no_grad():
        x = _preprocess_community_forensics(pil_img)
        logit = float(model(pixel_values=x).logits[0, 0].item())
        return logit, float(torch.sigmoid(torch.tensor(logit)).item())


def score_cf_direct_resize(model, pil_img: Image.Image) -> tuple[float, float]:
    tf = transforms.Compose([
        transforms.Resize((384, 384), interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.ToTensor(),
        transforms.Normalize(mean=_CLIP_MEAN, std=_CLIP_STD),
    ])
    with torch.no_grad():
        logit = float(model(pixel_values=tf(pil_img.convert("RGB")).unsqueeze(0)).logits[0, 0].item())
        return logit, float(torch.sigmoid(torch.tensor(logit)).item())


def main():
    from transformers import AutoImageProcessor, ViTForImageClassification

    settings = get_settings()
    cache = str(Path(settings.model_weights_path))
    cf = ViTForImageClassification.from_pretrained(settings.ai_gen_model_id, cache_dir=cache)
    cf.eval()

    dima_id = "dima806/ai_vs_real_image_detection"
    dima_proc = AutoImageProcessor.from_pretrained(dima_id, cache_dir=cache)
    dima = ViTForImageClassification.from_pretrained(dima_id, cache_dir=cache)
    dima.eval()

    img = ImageOps.exif_transpose(Image.open(TEST2)).convert("RGB")
    w, h = img.size
    print(f"\n=== TEST_2.JPEG ({w}x{h}) MULTI-SCALE AUDIT ===")
    l_g, p_g = score_cf(cf, img)
    l_d, p_d = score_cf_direct_resize(cf, img)
    print(f"CF global (shortest=440 center_crop=384): logit={l_g:.4f} prob={p_g:.4f}")
    print(f"CF direct resize (384x384):               logit={l_d:.4f} prob={p_d:.4f}")

    # 3 vertical overlapping square tiles across portrait image
    print("CF 3x vertical overlapping square tiles (900x900):")
    for name, y1 in [("top", 0), ("middle", (h - w) // 2), ("bottom", h - w)]:
        crop = img.crop((0, y1, w, y1 + w))
        lt, pt = score_cf(cf, crop)
        print(f"  {name:8s} y=[{y1:4d},{y1+w:4d}]: logit={lt:.4f} prob={pt:.4f}")

    # 3x4 overlapping smaller tiles (450x450)
    print("CF fine 2x3 overlapping tiles (500x500):")
    side = 500
    for r, y1 in enumerate([0, 350, 700, 1100]):
        for c, x1 in enumerate([0, 400]):
            crop = img.crop((x1, y1, x1 + side, y1 + side))
            lt, pt = score_cf(cf, crop)
            print(f"  tile r{r}c{c} [{x1},{y1},{x1+side},{y1+side}]: logit={lt:+.3f} prob={pt:.4f}")

    # dima806 check
    with torch.no_grad():
        logits = dima(**dima_proc(images=img, return_tensors="pt")).logits[0]
        probs = torch.softmax(logits, dim=0)
        print(f"dima806 global: id2label={dima.config.id2label} probs={probs.tolist()}")

    # Check Torchvision MobileNetV3 SSDLite person detector!
    print("\n=== PERSON DETECTION (ssdlite320_mobilenet_v3_large, COCO) ===")
    try:
        from torchvision.models.detection import SSDLite320_MobileNet_V3_Large_Weights, ssdlite320_mobilenet_v3_large
        weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
        det = ssdlite320_mobilenet_v3_large(weights=weights)
        det.eval()
        tf_det = weights.transforms()
        with torch.no_grad():
            out = det([tf_det(img)])[0]
        cats = weights.meta["categories"]
        persons = []
        for box, lbl, sc in zip(out["boxes"], out["labels"], out["scores"]):
            sc_v = float(sc.item())
            cat = cats[int(lbl.item())]
            if sc_v >= 0.35:
                b = [int(round(v)) for v in box.tolist()]
                print(f"  detected: {cat:12s} score={sc_v:.3f} box={b}")
                if cat == "person":
                    persons.append((b, sc_v))
        for b, sc_v in persons:
            x1, y1, x2, y2 = b
            bw, bh = x2 - x1, y2 - y1
            pad = int(max(bw, bh) * 0.15)
            px1, py1 = max(0, x1 - pad), max(0, y1 - pad)
            px2, py2 = min(w, x2 + pad), min(h, y2 + pad)
            pcrop = img.crop((px1, py1, px2, py2))
            lp, pp = score_cf(cf, pcrop)
            print(f"  -> CF on person crop [{px1},{py1},{px2},{py2}] (conf={sc_v:.3f}): logit={lp:+.4f} prob={pp:.4f}")
    except Exception as exc:
        print("  SSDLite check error:", exc)

    # Video widescreen diagnostic: sample 6 frames that previously scored LOW (<0.05) on OpenART
    print("\n=== OPENART_SHORTFILM_1.MOV WIDESCREEN MULTI-CROP AUDIT ===")
    cap = cv2.VideoCapture(str(VID))
    test_ts = [0.0, 3.0, 13.0, 17.0, 30.0, 32.0, 49.0]
    for ts in test_ts:
        cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
        ok, bgr = cap.read()
        if not ok:
            continue
        fimg = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        fw, fh = fimg.size  # 1280x720
        _, p_c = score_cf(cf, fimg)
        _, p_l = score_cf(cf, fimg.crop((0, 0, fh, fh)))
        _, p_r = score_cf(cf, fimg.crop((fw - fh, 0, fw, fh)))
        _, p_sq = score_cf_direct_resize(cf, fimg)
        with torch.no_grad():
            d_probs = torch.softmax(dima(**dima_proc(images=fimg, return_tensors="pt")).logits[0], dim=0)
            p_dima = float(d_probs[1].item())
        print(f"  t={ts:4.1f}s | CF_center={p_c:.4f} | CF_left={p_l:.4f} | CF_right={p_r:.4f} | CF_full384={p_sq:.4f} | dima806={p_dima:.4f}")
    cap.release()


if __name__ == "__main__":
    main()
