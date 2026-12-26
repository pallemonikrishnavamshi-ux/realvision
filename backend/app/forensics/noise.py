"""Local noise-residual variance map (supplementary forgery consistency cue)."""

import io
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image


def compute_noise_consistency(
    image: Image.Image,
    max_dim: int = 768,
    grid_size: int = 16,
) -> Tuple[bytes, Dict[str, Any], str]:
    """
    Estimates high-frequency noise residual energy per spatial block using a
    discrete Laplacian filter. Highlights regions whose local noise variance
    diverges from the image median (potential splicing or heavy retouching cue).

    Explicitly documented as a statistical cue — NOT a trained forgery classifier.
    """
    gray = image.convert("L")
    if max(gray.size) > max_dim:
        gray_work = gray.copy()
        gray_work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    else:
        gray_work = gray

    arr = np.asarray(gray_work, dtype=np.float32)
    h, w = arr.shape
    lap = np.abs(cv2.Laplacian(arr, cv2.CV_32F, ksize=3))

    bh = max(8, h // grid_size)
    bw = max(8, w // grid_size)
    gh = max(1, h // bh)
    gw = max(1, w // bw)

    block_map = np.zeros((gh, gw), dtype=np.float32)
    for r in range(gh):
        for c in range(gw):
            patch = lap[r * bh : (r + 1) * bh, c * bw : (c + 1) * bw]
            # Robust median absolute deviation proxy reduces edge dominance
            block_map[r, c] = float(np.median(patch))

    med = float(np.median(block_map))
    iqr = float(np.percentile(block_map, 75) - np.percentile(block_map, 25))
    deviation_map = np.abs(block_map - med)
    max_dev = float(deviation_map.max())
    outlier_ratio = float((deviation_map > (iqr * 2.5 + 1.0)).mean())
    cv_val = float(block_map.std() / (block_map.mean() + 1e-6))

    # Normalize deviation for visualization
    scale_denom = max(max_dev, 1e-6)
    norm_dev = np.clip((deviation_map / scale_denom) * 255.0, 0, 255).astype(np.uint8)
    upscaled = cv2.resize(norm_dev, (w, h), interpolation=cv2.INTER_CUBIC)
    colored_bgr = cv2.applyColorMap(upscaled, cv2.COLORMAP_MAGMA)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    out_buf = io.BytesIO()
    Image.fromarray(colored_rgb).save(out_buf, format="PNG", optimize=True)

    measurements = {
        "grid_blocks": f"{gw}x{gh}",
        "median_residual": round(med, 3),
        "iqr_residual": round(iqr, 3),
        "max_block_deviation": round(max_dev, 3),
        "noise_cv": round(cv_val, 3),
        "outlier_block_ratio": round(outlier_ratio, 4),
    }

    if outlier_ratio > 0.12:
        cue = (
            "Noticeable variance in local noise residuals across regions. This can appear around "
            "spliced/composited elements, blurred backgrounds (portrait bokeh), or flat synthetic surfaces."
        )
    else:
        cue = (
            "Local noise-residual levels remain fairly consistent across spatial blocks."
        )

    explanation = (
        f"Laplacian median noise-residual analysis across {gw}×{gh} blocks yielded median residual {med:.2f} "
        f"(outlier ratio: {outlier_ratio * 100:.1f}%, CV: {cv_val:.2f}). {cue} "
        "This is a traditional statistical cue rather than a trained splicing-detection neural network."
    )
    return out_buf.getvalue(), measurements, explanation
