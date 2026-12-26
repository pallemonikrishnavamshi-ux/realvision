"""Generates small synthetic sample media ONLY for automated E2E pipeline testing."""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent.parent / "backend" / "data" / "tmp" / "samples"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_test_image(path: Path) -> None:
    arr = np.zeros((480, 640, 3), dtype=np.uint8)
    for y in range(480):
        for x in range(640):
            arr[y, x] = (
                int(60 + 140 * x / 640),
                int(90 + 120 * y / 480),
                int(160 - 80 * x / 640),
            )
    img = Image.fromarray(arr)
    draw = ImageDraw.Draw(img)
    draw.rectangle([180, 120, 460, 360], outline=(245, 245, 245), width=3)
    draw.ellipse([240, 160, 400, 320], fill=(220, 210, 195))
    img.save(path, format="JPEG", quality=92)
    print(f"Created test image: {path} ({path.stat().st_size} bytes)")


def make_test_video(path: Path, seconds: int = 5, fps: int = 10) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, fps, (320, 240))
    total = seconds * fps
    for i in range(total):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        t = i / max(1, total - 1)
        frame[:, :, 0] = int(40 + 160 * t)
        frame[:, :, 1] = int(100 + 80 * (1 - t))
        frame[:, :, 2] = 150
        cx = int(40 + 240 * t)
        cv2.circle(frame, (cx, 120), 32, (255, 255, 255), -1)
        cv2.putText(frame, f"t={i / fps:.1f}s", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        writer.write(frame)
    writer.release()
    print(f"Created test video: {path} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    make_test_image(OUT_DIR / "sample_test.jpg")
    make_test_video(OUT_DIR / "sample_test.mp4")
