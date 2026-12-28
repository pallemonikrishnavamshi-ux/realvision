"""Face detection, 5-landmark geometry validation, and face quality assessment.

Primary backend: OpenCV FaceDetectorYN (YuNet `face_detection_yunet_2023mar.onnx`, MIT license,
SHA-256: 8F2383E4DD3CFBB4553EA8718107FC0423210DC964F9F4280604804ED2552FA4).
Replaces Haar profileface cascades which produce false-positive face boxes on clothing, floors,
and shadows (e.g., 84x84 shoe crop flagged at 97.5% by EfficientNet-B4 on Case B).

Fallback: OpenCV Haar frontal cascades only (if ONNX model file is missing).
"""

import logging
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

_DEFAULT_YUNET_PATH = Path(__file__).resolve().parent / "weights" / "face_detection_yunet_2023mar.onnx"


def _box_iou(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
    x1 = max(a[0], b[0])
    y1 = max(a[1], b[1])
    x2 = min(a[2], b[2])
    y2 = min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def _deduplicate_boxes(
    boxes: List[Dict[str, Any]],
    iou_threshold: float = 0.35,
) -> List[Dict[str, Any]]:
    ordered = sorted(
        boxes,
        key=lambda d: (
            d["det_confidence"],
            (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]),
        ),
        reverse=True,
    )
    kept: List[Dict[str, Any]] = []
    for candidate in ordered:
        if all(_box_iou(candidate["bbox"], existing["bbox"]) < iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


def assess_face_quality(
    crop_bgr: np.ndarray,
    raw_box_wh: Tuple[float, float],
    det_confidence: float,
    landmarks: Optional[Dict[str, Tuple[float, float]]] = None,
    min_valid_px: int = 40,
    min_det_conf: float = 0.72,
    max_yaw_proxy: float = 0.65,
    min_eye_ratio: float = 0.22,
    min_laplacian_var: float = 25.0,
) -> Dict[str, Any]:
    """
    Scientifically grounded quality gating before feeding any face crop into a
    facial deepfake classifier (EfficientNet-B4 trained on aligned human faces).
    """
    fw, fh = float(raw_box_wh[0]), float(raw_box_wh[1])
    min_dim = min(fw, fh)
    reasons: List[str] = []
    hard_fail = False

    if crop_bgr.size == 0:
        return {
            "quality_status": "insufficient_quality",
            "usable": False,
            "face_width_px": round(fw, 1),
            "face_height_px": round(fh, 1),
            "det_confidence": round(det_confidence, 4),
            "reasons": ["Empty crop region."],
        }

    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
    lap_var = float(cv2.Laplacian(gray, cv2.CV_32F).var())
    mean_lum = float(np.mean(gray))
    std_lum = float(np.std(gray))

    if det_confidence < min_det_conf:
        hard_fail = True
        reasons.append(f"Low detector confidence ({det_confidence:.2f} < {min_det_conf:.2f}).")

    if min_dim < min_valid_px:
        hard_fail = True
        reasons.append(f"Face too small ({int(fw)}x{int(fh)}px < {min_valid_px}px minimum).")

    if lap_var < min_laplacian_var:
        hard_fail = True
        reasons.append(f"Severe blur / low sharpness (Laplacian var {lap_var:.1f} < {min_laplacian_var:.1f}).")

    if mean_lum < 18.0 or mean_lum > 238.0:
        hard_fail = True
        reasons.append(f"Extreme exposure (mean luminance {mean_lum:.1f}).")

    if std_lum < 12.0:
        hard_fail = True
        reasons.append(f"Very low contrast / flat patch (std {std_lum:.1f}).")

    eye_ratio: Optional[float] = None
    yaw_proxy: Optional[float] = None
    landmark_order_ok: Optional[bool] = None

    if landmarks is not None:
        re_x, re_y = landmarks["right_eye"]
        le_x, le_y = landmarks["left_eye"]
        nose_x, nose_y = landmarks["nose"]
        rm_x, rm_y = landmarks["right_mouth"]
        lm_x, lm_y = landmarks["left_mouth"]

        eye_dx = abs(le_x - re_x)
        eye_ratio = eye_dx / max(fw, 1.0)
        eye_mid_x = 0.5 * (re_x + le_x)
        yaw_proxy = abs(nose_x - eye_mid_x) / max(eye_dx, 1.0)
        avg_eye_y = 0.5 * (re_y + le_y)
        avg_mouth_y = 0.5 * (rm_y + lm_y)
        landmark_order_ok = (avg_eye_y < nose_y < avg_mouth_y)

        if not landmark_order_ok:
            hard_fail = True
            reasons.append("Invalid vertical facial landmark geometry (possible false detection or heavy occlusion).")
        if eye_ratio < min_eye_ratio:
            hard_fail = True
            reasons.append(f"Inter-eye span too narrow ({eye_ratio:.2f} < {min_eye_ratio:.2f}; extreme side profile).")
        if yaw_proxy > max_yaw_proxy:
            hard_fail = True
            reasons.append(f"Excessive head yaw / profile pose (yaw proxy {yaw_proxy:.2f} > {max_yaw_proxy:.2f}).")

    # Classify into valid / low_quality (borderline usable) / insufficient_quality (rejected)
    if hard_fail:
        status = "insufficient_quality"
        usable = False
    elif min_dim < 72 or lap_var < 55.0 or (yaw_proxy is not None and yaw_proxy > 0.42):
        status = "low_quality"
        usable = True
        reasons.append("Borderline resolution, sharpness, or pose angle — interpret facial score cautiously.")
    else:
        status = "valid"
        usable = True

    return {
        "quality_status": status,
        "usable": usable,
        "face_width_px": round(fw, 1),
        "face_height_px": round(fh, 1),
        "det_confidence": round(det_confidence, 4),
        "laplacian_var": round(lap_var, 1),
        "brightness": round(mean_lum, 1),
        "contrast": round(std_lum, 1),
        "eye_distance_ratio": round(eye_ratio, 3) if eye_ratio is not None else None,
        "yaw_proxy": round(yaw_proxy, 3) if yaw_proxy is not None else None,
        "landmark_order_ok": landmark_order_ok,
        "reasons": reasons,
    }


class FaceDetector:
    """
    Detects human faces using:
      1. OpenCV FaceDetectorYN (YuNet MIT ONNX, 5 landmarks, ~232 KB) — primary
      2. OpenCV Haar frontal cascades only — emergency fallback if ONNX missing.
         (Haar profileface cascade intentionally disabled due to high false-positive rate.)
    """

    def __init__(self, weights_dir: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self.backend = "haar_frontal_fallback"
        self.yunet = None
        self.frontal_default = None
        self.frontal_alt2 = None

        yunet_candidates = []
        if weights_dir is not None:
            yunet_candidates.append(weights_dir / "face_detection_yunet_2023mar.onnx")
        yunet_candidates.append(_DEFAULT_YUNET_PATH)

        for yp in yunet_candidates:
            if yp.exists() and yp.stat().st_size > 100_000 and hasattr(cv2, "FaceDetectorYN"):
                try:
                    self.yunet = cv2.FaceDetectorYN.create(
                        model=str(yp),
                        config="",
                        input_size=(320, 320),
                        score_threshold=0.55,
                        nms_threshold=0.30,
                        top_k=5000,
                    )
                    self.backend = "opencv_yunet_2023mar"
                    logger.info("Loaded YuNet neural face detector (5 landmarks): %s", yp)
                    break
                except Exception as exc:
                    logger.warning("Failed to load YuNet ONNX (%s), using Haar fallback: %s", yp, exc)

        base = Path(cv2.data.haarcascades)
        if (base / "haarcascade_frontalface_default.xml").exists():
            self.frontal_default = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
        if (base / "haarcascade_frontalface_alt2.xml").exists():
            self.frontal_alt2 = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_alt2.xml"))

    def detect_faces_with_quality(
        self,
        image: Image.Image,
        margin_ratio: float = 0.25,
        min_valid_px: int = 40,
        min_det_conf: float = 0.72,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """
        Returns (usable_faces, rejected_faces).
        Each entry dict contains: bbox, crop (PIL RGB), det_confidence, quality, landmarks, detector.
        Sorted by largest face area first.
        """
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        raw_entries: List[Dict[str, Any]] = []

        if self.yunet is not None:
            # Downscale very large images only for detection speed; map coords back to original res
            max_side = 1280.0
            scale = min(1.0, max_side / float(max(h, w)))
            det_w = max(32, int(round(w * scale)))
            det_h = max(32, int(round(h * scale)))
            det_bgr = cv2.resize(bgr, (det_w, det_h)) if scale < 1.0 else bgr

            with self._lock:
                self.yunet.setInputSize((det_w, det_h))
                _, faces = self.yunet.detect(det_bgr)

            if faces is not None:
                inv = 1.0 / scale
                for f in faces:
                    fx, fy, fw, fh = [float(v) * inv for v in f[:4]]
                    conf = float(f[-1])
                    landmarks = {
                        "right_eye": (float(f[4]) * inv, float(f[5]) * inv),
                        "left_eye": (float(f[6]) * inv, float(f[7]) * inv),
                        "nose": (float(f[8]) * inv, float(f[9]) * inv),
                        "right_mouth": (float(f[10]) * inv, float(f[11]) * inv),
                        "left_mouth": (float(f[12]) * inv, float(f[13]) * inv),
                    }
                    x1, y1 = max(0, int(round(fx))), max(0, int(round(fy)))
                    x2, y2 = min(w, int(round(fx + fw))), min(h, int(round(fy + fh)))
                    if x2 <= x1 or y2 <= y1:
                        continue
                    raw_entries.append({
                        "bbox": (x1, y1, x2, y2),
                        "raw_wh": (fw, fh),
                        "det_confidence": conf,
                        "landmarks": landmarks,
                        "detector": self.backend,
                    })
        else:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            scale = min(1.0, 1280.0 / float(max(h, w)))
            gray_det = cv2.resize(gray, (int(w * scale), int(h * scale))) if scale < 1.0 else gray
            ms = max(32, int(min_valid_px * scale))
            for cname, cascade, cscore in [
                ("haar_frontal_default", self.frontal_default, 0.85),
                ("haar_frontal_alt2", self.frontal_alt2, 0.80),
            ]:
                if cascade is None or raw_entries:
                    continue
                found = cascade.detectMultiScale(gray_det, scaleFactor=1.1, minNeighbors=7, minSize=(ms, ms))
                for (fx, fy, fw, fh) in found:
                    inv = 1.0 / scale
                    raw_entries.append({
                        "bbox": (
                            max(0, int(fx * inv)),
                            max(0, int(fy * inv)),
                            min(w, int((fx + fw) * inv)),
                            min(h, int((fy + fh) * inv)),
                        ),
                        "raw_wh": (float(fw * inv), float(fh * inv)),
                        "det_confidence": cscore,
                        "landmarks": None,
                        "detector": cname,
                    })

        deduped = _deduplicate_boxes(raw_entries)
        deduped.sort(key=lambda d: (d["bbox"][2] - d["bbox"][0]) * (d["bbox"][3] - d["bbox"][1]), reverse=True)

        usable: List[Dict[str, Any]] = []
        rejected: List[Dict[str, Any]] = []
        pil_rgb = image.convert("RGB")

        for item in deduped:
            x1, y1, x2, y2 = item["bbox"]
            bw, bh = x2 - x1, y2 - y1
            raw_crop_bgr = bgr[y1:y2, x1:x2]
            quality = assess_face_quality(
                raw_crop_bgr,
                item["raw_wh"],
                item["det_confidence"],
                landmarks=item["landmarks"],
                min_valid_px=min_valid_px,
                min_det_conf=min_det_conf,
            )

            # Aspect-preserving padded square-ish crop around the face for EfficientNet-B4
            mx = int(bw * margin_ratio)
            my = int(bh * margin_ratio)
            cx1, cy1 = max(0, x1 - mx), max(0, y1 - my)
            cx2, cy2 = min(w, x2 + mx), min(h, y2 + my)
            entry = {
                "bbox": (cx1, cy1, cx2, cy2),
                "raw_bbox": (x1, y1, x2, y2),
                "crop": pil_rgb.crop((cx1, cy1, cx2, cy2)),
                "det_confidence": round(item["det_confidence"], 4),
                "quality": quality,
                "landmarks": item["landmarks"],
                "detector": item["detector"],
            }
            if quality["usable"]:
                usable.append(entry)
            else:
                rejected.append(entry)

        return usable, rejected

    def detect_faces(
        self,
        image: Image.Image,
        margin_ratio: float = 0.25,
        min_size_px: int = 40,
        confidence_threshold: float = 0.72,
        include_profile: bool = False,
    ) -> List[Tuple[Tuple[int, int, int, int], Image.Image, float]]:
        """Backwards-compatible wrapper returning only quality-verified usable faces."""
        usable, _rejected = self.detect_faces_with_quality(
            image,
            margin_ratio=margin_ratio,
            min_valid_px=min_size_px,
            min_det_conf=confidence_threshold,
        )
        return [(f["bbox"], f["crop"], f["det_confidence"]) for f in usable]
