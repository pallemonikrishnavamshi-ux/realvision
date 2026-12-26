"""Face detection and cropping for facial deepfake analysis (frontal + profile + optional DNN)."""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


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
    boxes: List[Tuple[Tuple[int, int, int, int], float, str]],
    iou_threshold: float = 0.35,
) -> List[Tuple[Tuple[int, int, int, int], float, str]]:
    """Simple NMS keeping highest priority/largest boxes."""
    ordered = sorted(
        boxes,
        key=lambda item: (item[1], (item[0][2] - item[0][0]) * (item[0][3] - item[0][1])),
        reverse=True,
    )
    kept: List[Tuple[Tuple[int, int, int, int], float, str]] = []
    for candidate in ordered:
        if all(_box_iou(candidate[0], existing[0]) < iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


class FaceDetector:
    """
    Detects human faces using:
      1. Optional OpenCV DNN ResNet-10 SSD (if Caffe weights exist locally)
      2. OpenCV built-in Haar Cascades: frontal_default, frontal_alt2, AND profileface
         (both original left-facing and horizontally-flipped right-facing passes).

    Zero external downloads required by default. Handles side-profile faces cleanly.
    """

    def __init__(self, weights_dir: Optional[Path] = None) -> None:
        self.backend = "haar_frontal_and_profile"
        self.dnn_net = None
        self.frontal_default = None
        self.frontal_alt2 = None
        self.profile_cascade = None

        if weights_dir is not None:
            proto = weights_dir / "deploy.prototxt"
            caffemodel = weights_dir / "res10_300x300_ssd_iter_140000.caffemodel"
            if proto.exists() and caffemodel.exists():
                try:
                    self.dnn_net = cv2.dnn.readNetFromCaffe(str(proto), str(caffemodel))
                    self.backend = "opencv_dnn_resnet10_ssd"
                    logger.info("Loaded OpenCV DNN ResNet-10 SSD face detector.")
                except Exception as exc:
                    logger.warning("Failed to load DNN face detector, using Haar cascades: %s", exc)

        base = Path(cv2.data.haarcascades)
        if (base / "haarcascade_frontalface_default.xml").exists():
            self.frontal_default = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
        if (base / "haarcascade_frontalface_alt2.xml").exists():
            self.frontal_alt2 = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_alt2.xml"))
        if (base / "haarcascade_profileface.xml").exists():
            self.profile_cascade = cv2.CascadeClassifier(str(base / "haarcascade_profileface.xml"))

    def detect_faces(
        self,
        image: Image.Image,
        margin_ratio: float = 0.25,
        min_size_px: int = 40,
        confidence_threshold: float = 0.55,
        include_profile: bool = True,
    ) -> List[Tuple[Tuple[int, int, int, int], Image.Image, float]]:
        """
        Returns list of (bbox_xyxy, cropped_pil_face, score), sorted by largest area first.
        """
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        raw_boxes: List[Tuple[Tuple[int, int, int, int], float, str]] = []

        if self.dnn_net is not None:
            blob = cv2.dnn.blobFromImage(
                cv2.resize(bgr, (300, 300)), 1.0, (300, 300), (104.0, 177.0, 123.0)
            )
            self.dnn_net.setInput(blob)
            detections = self.dnn_net.forward()
            for i in range(detections.shape[2]):
                conf = float(detections[0, 0, i, 2])
                if conf < confidence_threshold:
                    continue
                x1, y1, x2, y2 = (detections[0, 0, i, 3:7] * np.array([w, h, w, h])).astype(int)
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(w, x2), min(h, y2)
                if (x2 - x1) >= min_size_px and (y2 - y1) >= min_size_px:
                    raw_boxes.append(((int(x1), int(y1), int(x2), int(y2)), conf, "dnn"))
        else:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            scale = 1.0
            if max(h, w) > 1280:
                scale = 1280.0 / max(h, w)
                gray_det = cv2.resize(gray, (int(w * scale), int(h * scale)))
            else:
                gray_det = gray
            det_h, det_w = gray_det.shape[:2]
            ms = max(28, int(min_size_px * scale))

            # 1. Frontal faces (default + alt2; minNeighbors=6 suppresses cartoon/UI false positives)
            if self.frontal_default is not None:
                faces = self.frontal_default.detectMultiScale(
                    gray_det, scaleFactor=1.1, minNeighbors=6, minSize=(ms, ms)
                )
                for (fx, fy, fw, fh) in faces:
                    raw_boxes.append((
                        (int(fx / scale), int(fy / scale), int((fx + fw) / scale), int((fy + fh) / scale)),
                        0.95,
                        "frontal_default",
                    ))
            if not raw_boxes and self.frontal_alt2 is not None:
                faces = self.frontal_alt2.detectMultiScale(
                    gray_det, scaleFactor=1.1, minNeighbors=6, minSize=(ms, ms)
                )
                for (fx, fy, fw, fh) in faces:
                    raw_boxes.append((
                        (int(fx / scale), int(fy / scale), int((fx + fw) / scale), int((fy + fh) / scale)),
                        0.90,
                        "frontal_alt2",
                    ))

            # 2. Side-profile faces (left-facing & flipped right-facing)
            if include_profile and not raw_boxes and self.profile_cascade is not None:
                pf_left = self.profile_cascade.detectMultiScale(
                    gray_det, scaleFactor=1.1, minNeighbors=4, minSize=(ms, ms)
                )
                for (fx, fy, fw, fh) in pf_left:
                    raw_boxes.append((
                        (int(fx / scale), int(fy / scale), int((fx + fw) / scale), int((fy + fh) / scale)),
                        0.80,
                        "profile_left",
                    ))
                gray_flip = cv2.flip(gray_det, 1)
                pf_right = self.profile_cascade.detectMultiScale(
                    gray_flip, scaleFactor=1.1, minNeighbors=4, minSize=(ms, ms)
                )
                for (fx, fy, fw, fh) in pf_right:
                    x1 = int((det_w - fx - fw) / scale)
                    x2 = int((det_w - fx) / scale)
                    y1 = int(fy / scale)
                    y2 = int((fy + fh) / scale)
                    raw_boxes.append(((max(0, x1), max(0, y1), min(w, x2), min(h, y2)), 0.80, "profile_right"))

        deduped = _deduplicate_boxes(raw_boxes)
        deduped.sort(key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]), reverse=True)

        results: List[Tuple[Tuple[int, int, int, int], Image.Image, float]] = []
        for (x1, y1, x2, y2), conf, _src in deduped:
            bw, bh = x2 - x1, y2 - y1
            mx = int(bw * margin_ratio)
            my = int(bh * margin_ratio)
            cx1 = max(0, x1 - mx)
            cy1 = max(0, y1 - my)
            cx2 = min(w, x2 + mx)
            cy2 = min(h, y2 + my)
            crop = image.convert("RGB").crop((cx1, cy1, cx2, cy2))
            results.append(((cx1, cy1, cx2, cy2), crop, round(conf, 4)))

        return results
