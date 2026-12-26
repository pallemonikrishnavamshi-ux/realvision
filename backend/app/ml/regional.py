"""
Multi-scale aspect-preserving cropping, overlapping patch regional scoring,
and lightweight person-region locator (SSDLite MobileNetV3, COCO, BSD license).

Important:
  - SSDLite locates person/object bounding boxes for forensic cropping only.
    It does NOT itself classify AI-generated or manipulated content.
  - Regional synthetic score maps are patch-level detector outputs mapped back
    to image coordinates — NOT Grad-CAM or pixel-level segmentation masks.
"""

import io
import logging
import threading
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw

logger = logging.getLogger(__name__)


def build_aspect_preserving_crops(
    image: Image.Image,
    ratio_threshold: float = 1.25,
) -> List[Tuple[str, Tuple[int, int, int, int], Image.Image]]:
    """
    Prevents CenterCrop(384) from discarding >40-50% of portrait or widescreen frames.
    Returns up to 3 overlapping full-span square crops:
      - Square-ish image: [("full", (0, 0, w, h), img)]
      - Landscape (w > h): left, center, right
      - Portrait (h > w):  top, middle, bottom
    """
    w, h = image.size
    ratio = max(w, h) / max(1.0, float(min(w, h)))
    if ratio < ratio_threshold:
        return [("full", (0, 0, w, h), image)]

    if w > h:
        s = h
        cx = (w - s) // 2
        boxes = [
            ("left", (0, 0, s, s)),
            ("center", (cx, 0, cx + s, s)),
            ("right", (w - s, 0, w, s)),
        ]
    else:
        s = w
        cy = (h - s) // 2
        boxes = [
            ("top", (0, 0, s, s)),
            ("middle", (0, cy, s, cy + s)),
            ("bottom", (0, h - s, s, h)),
        ]
    return [(label, box, image.crop(box)) for label, box in boxes]


def build_overlapping_tiles(
    image: Image.Image,
    max_tiles: int = 8,
) -> List[Tuple[str, Tuple[int, int, int, int], Image.Image]]:
    """
    Builds a balanced overlapping square tile grid covering the full image
    to surface localized AI-inserted people/objects/seams missed by global scoring.
    """
    w, h = image.size
    short = min(w, h)
    # Use ~55% of shorter edge so tiles preserve rich local context without going too tiny
    side = max(256, int(round(short * 0.56)))
    side = min(side, w, h)

    def _axis_positions(length: int, tile: int, max_steps: int) -> List[int]:
        if length <= tile:
            return [0]
        # Guarantee full coverage with overlap
        steps = min(max_steps, max(2, int(np.ceil((length - tile) / (tile * 0.65))) + 1))
        return sorted(set(int(round(i * (length - tile) / (steps - 1))) for i in range(steps)))

    if h >= w:
        xs = _axis_positions(w, side, 2)
        ys = _axis_positions(h, side, max(2, max_tiles // len(xs)))
    else:
        ys = _axis_positions(h, side, 2)
        xs = _axis_positions(w, side, max(2, max_tiles // len(ys)))

    tiles: List[Tuple[str, Tuple[int, int, int, int], Image.Image]] = []
    for r, y in enumerate(ys):
        for c, x in enumerate(xs):
            box = (x, y, min(w, x + side), min(h, y + side))
            tiles.append((f"r{r}c{c}", box, image.crop(box)))
            if len(tiles) >= max_tiles:
                return tiles
    return tiles


def render_regional_score_map(
    original_image: Image.Image,
    regions: List[Dict[str, Any]],
    threshold: float = 0.15,
    alpha: float = 0.42,
) -> bytes:
    """
    Accumulates overlapping regional synthetic detector scores onto an image canvas
    (averaging overlapping predictions) and draws bounding boxes around elevated regions.

    Clearly distinct from Grad-CAM — represents patch-level detector outputs mapped to coords.
    """
    rgb = np.asarray(original_image.convert("RGB"))
    fh, fw = rgb.shape[:2]
    acc = np.zeros((fh, fw), dtype=np.float32)
    cnt = np.zeros((fh, fw), dtype=np.float32)

    for reg in regions:
        x1, y1, x2, y2 = reg["bbox"]
        sc = float(reg["score"])
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(fw, x2), min(fh, y2)
        if x2 > x1 and y2 > y1:
            acc[y1:y2, x1:x2] += sc
            cnt[y1:y2, x1:x2] += 1.0

    score_map = np.divide(acc, cnt, out=np.zeros_like(acc), where=cnt > 0)
    # Soft blur so tile borders transition gently
    score_map = cv2.GaussianBlur(score_map, (21, 21), 0)
    score_uint8 = np.clip(score_map * 255.0, 0, 255).astype(np.uint8)
    hm_bgr = cv2.applyColorMap(score_uint8, cv2.COLORMAP_INFERNO)
    hm_rgb = cv2.cvtColor(hm_bgr, cv2.COLOR_BGR2RGB)

    blended = np.clip(
        rgb.astype(np.float32) * (1.0 - alpha) + hm_rgb.astype(np.float32) * alpha,
        0,
        255,
    ).astype(np.uint8)
    pil_out = Image.fromarray(blended)
    draw = ImageDraw.Draw(pil_out)

    # Highlight elevated regions with clean crisp borders
    for reg in regions:
        if float(reg["score"]) >= threshold:
            x1, y1, x2, y2 = reg["bbox"]
            color = (239, 68, 68) if float(reg["score"]) >= 0.50 else (245, 158, 11)
            draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
            label = f"{reg['label']} {float(reg['score']) * 100:.1f}%"
            draw.rectangle([x1, max(0, y1 - 18), min(fw, x1 + len(label) * 7 + 8), max(18, y1)], fill=color)
            draw.text((x1 + 4, max(2, y1 - 15)), label, fill=(255, 255, 255))

    buf = io.BytesIO()
    pil_out.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


class PersonRegionLocator:
    """
    Lazy-loaded lightweight COCO person detector (`ssdlite320_mobilenet_v3_large`, 13.4 MB, BSD).
    Used strictly to propose person/upper-body bounding boxes for forensic cropping.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model = None
        self._transforms = None
        self._categories: List[str] = []
        self._load_error: Optional[str] = None
        self.loaded = False

    def load(self) -> bool:
        with self._lock:
            if self._model is not None:
                return True
            try:
                from torchvision.models.detection import (
                    SSDLite320_MobileNet_V3_Large_Weights,
                    ssdlite320_mobilenet_v3_large,
                )

                weights = SSDLite320_MobileNet_V3_Large_Weights.DEFAULT
                model = ssdlite320_mobilenet_v3_large(weights=weights)
                model.eval()
                self._model = model
                self._transforms = weights.transforms()
                self._categories = list(weights.meta["categories"])
                self.loaded = True
                self._load_error = None
                logger.info("Loaded SSDLite320 MobileNetV3 person locator.")
                return True
            except Exception as exc:
                self._load_error = str(exc)
                logger.warning("Person locator unavailable: %s", exc)
                return False

    def detect_persons(
        self,
        image: Image.Image,
        score_threshold: float = 0.50,
        max_persons: int = 3,
    ) -> List[Dict[str, Any]]:
        if not self.load():
            return []
        import torch

        rgb = image.convert("RGB")
        w, h = rgb.size
        with self._lock, torch.no_grad():
            inp = self._transforms(rgb)
            out = self._model([inp])[0]

        found: List[Dict[str, Any]] = []
        for box, lbl, sc in zip(out["boxes"], out["labels"], out["scores"]):
            cat = self._categories[int(lbl.item())]
            conf = float(sc.item())
            if cat != "person" or conf < score_threshold:
                continue
            x1, y1, x2, y2 = [max(0, int(round(v))) for v in box.tolist()]
            x2, y2 = min(w, x2), min(h, y2)
            bw, bh = x2 - x1, y2 - y1
            if bw < 48 or bh < 64:
                continue
            # Full padded person box
            px_pad = int(bw * 0.12)
            py_pad = int(bh * 0.08)
            full_box = (max(0, x1 - px_pad), max(0, y1 - py_pad), min(w, x2 + px_pad), min(h, y2 + py_pad))
            # Upper-body / head-and-shoulders crop (captures AI-insertion seams better than full legs/floor!)
            ub_h = max(int(bh * 0.52), bw)
            ub_y2 = min(h, y1 + ub_h)
            ub_box = (max(0, x1 - px_pad), max(0, y1 - py_pad), min(w, x2 + px_pad), ub_y2)
            found.append({
                "confidence": round(conf, 4),
                "person_bbox": list(full_box),
                "upper_body_bbox": list(ub_box),
            })

        found.sort(key=lambda d: (d["person_bbox"][2] - d["person_bbox"][0]) * (d["person_bbox"][3] - d["person_bbox"][1]), reverse=True)
        return found[:max_persons]


person_locator = PersonRegionLocator()
