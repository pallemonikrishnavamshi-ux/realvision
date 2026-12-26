"""Face detection and cropping for facial deepfake analysis."""

import logging
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


class FaceDetector:
    """
    Detects human faces using OpenCV's built-in Haar Cascade (fast, zero external download)
    or optional OpenCV DNN ResNet-10 SSD if weights exist locally.
    Returns tight crops with configurable context margin around each face.
    """

    def __init__(self, weights_dir: Optional[Path] = None) -> None:
        self.backend = "haar_cascade"
        self.dnn_net = None
        self.cascade = None

        if weights_dir is not None:
            proto = weights_dir / "deploy.prototxt"
            caffemodel = weights_dir / "res10_300x300_ssd_iter_140000.caffemodel"
            if proto.exists() and caffemodel.exists():
                try:
                    self.dnn_net = cv2.dnn.readNetFromCaffe(str(proto), str(caffemodel))
                    self.backend = "opencv_dnn_resnet10_ssd"
                    logger.info("Loaded OpenCV DNN ResNet-10 SSD face detector.")
                except Exception as exc:
                    logger.warning("Failed to load DNN face detector, using Haar cascade: %s", exc)

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        if Path(cascade_path).exists():
            self.cascade = cv2.CascadeClassifier(cascade_path)

    def detect_faces(
        self,
        image: Image.Image,
        margin_ratio: float = 0.25,
        min_size_px: int = 40,
        confidence_threshold: float = 0.55,
    ) -> List[Tuple[Tuple[int, int, int, int], Image.Image, float]]:
        """
        Returns list of (bbox_xyxy, cropped_pil_face, score), sorted by largest area first.
        """
        rgb = np.asarray(image.convert("RGB"))
        h, w = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        boxes: List[Tuple[Tuple[int, int, int, int], float]] = []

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
                    boxes.append(((int(x1), int(y1), int(x2), int(y2)), conf))
        elif self.cascade is not None:
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            # Downscale huge images for faster detection
            scale = 1.0
            if max(h, w) > 1280:
                scale = 1280.0 / max(h, w)
                gray_det = cv2.resize(gray, (int(w * scale), int(h * scale)))
            else:
                gray_det = gray

            faces = self.cascade.detectMultiScale(
                gray_det,
                scaleFactor=1.1,
                minNeighbors=5,
                minSize=(max(24, int(min_size_px * scale)), max(24, int(min_size_px * scale))),
            )
            for (fx, fy, fw, fh) in faces:
                x1 = int(fx / scale)
                y1 = int(fy / scale)
                x2 = int((fx + fw) / scale)
                y2 = int((fy + fh) / scale)
                boxes.append(((x1, y1, x2, y2), 1.0))

        # Sort largest face first
        boxes.sort(key=lambda item: (item[0][2] - item[0][0]) * (item[0][3] - item[0][1]), reverse=True)

        results: List[Tuple[Tuple[int, int, int, int], Image.Image, float]] = []
        for (x1, y1, x2, y2), conf in boxes:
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
