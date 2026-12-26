"""Genuine 2D Fast Fourier Transform (FFT) frequency spectrum analysis."""

import io
from typing import Any, Dict, Tuple

import cv2
import numpy as np
from PIL import Image


def compute_fft(
    image: Image.Image,
    max_dim: int = 512,
) -> Tuple[bytes, Dict[str, Any], str]:
    """
    Computes the centered 2D FFT log-magnitude spectrum of the grayscale image
    and extracts documented radial frequency energy statistics.
    """
    gray = image.convert("L")
    if max(gray.size) > max_dim:
        gray_work = gray.copy()
        gray_work.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    else:
        gray_work = gray

    arr = np.asarray(gray_work, dtype=np.float32)
    h, w = arr.shape

    # Apply Hann window to suppress border leakage spikes
    window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
    windowed = (arr - arr.mean()) * window

    f_transform = np.fft.fft2(windowed)
    f_shift = np.fft.fftshift(f_transform)
    magnitude = np.abs(f_shift)
    log_mag = np.log1p(magnitude)

    # Normalize to 0..255 for clean visualization
    lm_min, lm_max = float(log_mag.min()), float(log_mag.max())
    norm_mag = ((log_mag - lm_min) / (lm_max - lm_min + 1e-8) * 255.0).astype(np.uint8)
    colored_bgr = cv2.applyColorMap(norm_mag, cv2.COLORMAP_VIRIDIS)
    colored_rgb = cv2.cvtColor(colored_bgr, cv2.COLOR_BGR2RGB)

    # Resize to square for consistent display
    vis_size = min(512, max(256, max(h, w)))
    vis_img = Image.fromarray(colored_rgb).resize((vis_size, vis_size), Image.Resampling.BICUBIC)
    out_buf = io.BytesIO()
    vis_img.save(out_buf, format="PNG", optimize=True)

    # Radial frequency energy distribution (normalized distance 0..1 from DC center)
    cy, cx = h / 2.0, w / 2.0
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt(((yy - cy) / (h / 2.0 + 1e-6)) ** 2 + ((xx - cx) / (w / 2.0 + 1e-6)) ** 2)

    power = magnitude ** 2
    total_power = float(power.sum() + 1e-8)
    low_ratio = float(power[radius <= 0.25].sum() / total_power)
    mid_ratio = float(power[(radius > 0.25) & (radius <= 0.65)].sum() / total_power)
    high_ratio = float(power[radius > 0.65].sum() / total_power)

    # Measure high-frequency peakiness (potential periodic grid / upsampling artifacts)
    high_band = log_mag[radius > 0.45]
    if high_band.size > 0:
        hf_mean = float(high_band.mean())
        hf_std = float(high_band.std())
        hf_p99 = float(np.percentile(high_band, 99.5))
        peak_z = float((hf_p99 - hf_mean) / (hf_std + 1e-6))
    else:
        hf_mean = hf_std = hf_p99 = peak_z = 0.0

    if peak_z > 3.8:
        pattern_note = (
            "Pronounced isolated peaks appear in the outer frequency band. Such peaks can "
            "indicate periodic resampling, halftone patterns, JPEG block grids, or generative upsampling artifacts."
        )
    else:
        pattern_note = (
            "Frequency energy decays smoothly without extreme isolated outer-band spikes. "
            "Modern diffusion generators often mimic natural spectral decay closely."
        )

    measurements = {
        "analysis_resolution": f"{w}x{h}",
        "low_freq_energy_ratio": round(low_ratio, 4),
        "mid_freq_energy_ratio": round(mid_ratio, 4),
        "high_freq_energy_ratio": round(high_ratio, 4),
        "outer_band_peak_zscore": round(peak_z, 3),
        "mean_log_magnitude": round(float(log_mag.mean()), 3),
    }

    explanation = (
        f"2D FFT magnitude analysis (Hann-windowed grayscale, {w}x{h}) shows energy ratios of "
        f"{low_ratio * 100:.1f}% low, {mid_ratio * 100:.1f}% mid, and {high_ratio * 100:.1f}% high frequency "
        f"(outer-band peak z-score: {peak_z:.2f}). {pattern_note} "
        "Frequency patterns alone cannot conclusively identify AI-generated or forged imagery."
    )
    return out_buf.getvalue(), measurements, explanation
