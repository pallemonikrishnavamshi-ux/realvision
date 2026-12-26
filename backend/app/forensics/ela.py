"""Genuine Error Level Analysis (ELA) implementation."""

import io
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image, ImageChops


def compute_ela(
    image: Image.Image,
    jpeg_quality: int = 90,
    scale: int = 15,
    max_output_dim: int = 960,
) -> Tuple[bytes, Dict[str, Any], str]:
    """
    Recompresses image as JPEG at a controlled quality level and computes
    the amplified pixel-wise absolute difference.

    Returns (png_bytes, measurements, explanation).
    """
    rgb = image.convert("RGB")
    if max(rgb.size) > max_output_dim:
        rgb_work = rgb.copy()
        rgb_work.thumbnail((max_output_dim, max_output_dim), Image.Resampling.LANCZOS)
    else:
        rgb_work = rgb

    buf = io.BytesIO()
    rgb_work.save(buf, format="JPEG", quality=jpeg_quality)
    buf.seek(0)
    recompressed = Image.open(buf).convert("RGB")

    diff = ImageChops.difference(rgb_work, recompressed)
    diff_arr = np.asarray(diff, dtype=np.float32)

    mean_err = float(diff_arr.mean())
    std_err = float(diff_arr.std())
    max_err = float(diff_arr.max())
    p95_err = float(np.percentile(diff_arr, 95))

    # Block-wise variance (32x32 grid) to quantify regional inconsistency
    gray_diff = diff_arr.mean(axis=2)
    h, w = gray_diff.shape
    bh, bw = max(8, h // 12), max(8, w // 12)
    block_means = []
    for y in range(0, h - bh + 1, bh):
        for x in range(0, w - bw + 1, bw):
            block_means.append(float(gray_diff[y : y + bh, x : x + bw].mean()))
    if block_means:
        bm = np.array(block_means, dtype=np.float32)
        block_std = float(bm.std())
        block_cv = float(block_std / (bm.mean() + 1e-6))
        outlier_ratio = float((bm > (bm.mean() + 2.0 * bm.std())).mean()) if bm.std() > 0 else 0.0
    else:
        block_std = 0.0
        block_cv = 0.0
        outlier_ratio = 0.0

    # Amplified heatmap visualization (clean scientific inferno/magma map)
    amplified = np.clip(gray_diff * scale, 0, 255).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(amplified, cv2.COLORMAP_INFERNO)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    out_buf = io.BytesIO()
    Image.fromarray(colored_rgb).save(out_buf, format="PNG", optimize=True)

    # Also build neutral gray amplified stats description
    if outlier_ratio > 0.08 and block_cv > 0.75:
        consistency_note = (
            "Elevated localized error-level variation detected across image blocks. "
            "Brighter regions differ in JPEG recompression response; this can result from "
            "localized edits, splicing, text overlays, or natural high-contrast edges."
        )
    elif mean_err < 1.2:
        consistency_note = (
            "Low overall error level across the image, which is common in heavily compressed "
            "JPEGs, screenshots, or uniform scenes where ELA sensitivity is reduced."
        )
    else:
        consistency_note = (
            "Relatively uniform JPEG recompression error across the image. No strong localized "
            "compression-level outlier blocks stand out."
        )

    measurements = {
        "jpeg_quality": jpeg_quality,
        "amplification_scale": scale,
        "mean_error": round(mean_err, 3),
        "std_error": round(std_err, 3),
        "p95_error": round(p95_err, 3),
        "max_error": round(max_err, 3),
        "block_cv": round(block_cv, 3),
        "outlier_block_ratio": round(outlier_ratio, 4),
        "original_format": (image.format or "unknown").upper(),
    }

    explanation = (
        f"ELA recompressed the image at JPEG quality {jpeg_quality} and scaled pixel differences by {scale}x "
        f"(mean error: {mean_err:.2f}, 95th percentile: {p95_err:.2f}, block CV: {block_cv:.2f}). "
        f"{consistency_note} ELA is a supplementary forensic cue and does not independently prove manipulation; "
        "PNG/WebP images and multi-generation social media JPEGs frequently produce misleading error patterns."
    )
    return out_buf.getvalue(), measurements, explanation
