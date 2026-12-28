"""TRUEPIXEL Audio Deepfake Detection & Forensic Visualization Pipeline.

Uses `Gustking/wav2vec2-large-xlsr-deepfake-audio-classification` (Apache-2.0, XLS-R 53 multilingual).
Verified config.json id2label: {"0": "real", "1": "fake"} -> fake_index = 1.
Decodes WAV/FLAC/OGG natively via soundfile and MP3/M4A/AAC via bundled imageio-ffmpeg.
Generates genuine waveform & log-magnitude spectrogram PNGs via SciPy + Pillow (no matplotlib required).
"""

import io
import logging
import subprocess
import tempfile
import threading
import time
from math import gcd
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import soundfile as sf
from PIL import Image, ImageDraw
from scipy.signal import resample_poly, spectrogram

from app.core.config import get_settings

logger = logging.getLogger(__name__)

_TARGET_SR = 16000
_AUDIO_LOCK = threading.Lock()
_AUDIO_MODEL = None
_AUDIO_FE = None
_AUDIO_LOAD_ERR: Optional[str] = None
_AUDIO_LOAD_TIME_S: Optional[float] = None
_AUDIO_PARAM_COUNT: Optional[int] = None


def load_audio_model() -> bool:
    """Lazy singleton loader for the validated XLS-R audio deepfake detector."""
    global _AUDIO_MODEL, _AUDIO_FE, _AUDIO_LOAD_ERR, _AUDIO_LOAD_TIME_S, _AUDIO_PARAM_COUNT
    if _AUDIO_MODEL is not None:
        return True
    with _AUDIO_LOCK:
        if _AUDIO_MODEL is not None:
            return True
        settings = get_settings()
        try:
            import torch
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            t0 = time.perf_counter()
            logger.info("Loading audio deepfake model: %s", settings.audio_model_id)
            fe = AutoFeatureExtractor.from_pretrained(
                settings.audio_model_id,
                cache_dir=settings.model_weights_path,
            )
            model = AutoModelForAudioClassification.from_pretrained(
                settings.audio_model_id,
                cache_dir=settings.model_weights_path,
            )
            model.to(settings.model_device)
            model.eval()
            _AUDIO_FE = fe
            _AUDIO_MODEL = model
            _AUDIO_LOAD_TIME_S = round(time.perf_counter() - t0, 2)
            _AUDIO_PARAM_COUNT = int(sum(p.numel() for p in model.parameters()))
            _AUDIO_LOAD_ERR = None
            logger.info(
                "Loaded audio model %s (%d params) in %.2fs",
                settings.audio_model_id,
                _AUDIO_PARAM_COUNT,
                _AUDIO_LOAD_TIME_S,
            )
            return True
        except Exception as exc:
            _AUDIO_LOAD_ERR = str(exc)
            logger.exception("Failed to load audio deepfake model: %s", exc)
            return False


def get_audio_model_info() -> Dict[str, Any]:
    settings = get_settings()
    return {
        "id": settings.audio_model_id,
        "task": "audio_deepfake",
        "display_name": "Wav2Vec2-Large XLS-R Audio Deepfake Detector",
        "architecture": "Wav2Vec2ForSequenceClassification (wav2vec2-large-xlsr-53)",
        "version": settings.audio_model_version,
        "license": "Apache-2.0",
        "input_resolution": "16 kHz mono waveform (segmented 4.0s windows)",
        "normalization": "Zero-mean unit-variance per segment (Wav2Vec2FeatureExtractor)",
        "output_activation": "Softmax (2-class: 0=real, 1=fake)",
        "explainability": "Segment-level synthetic speech score timeline + waveform & spectrogram",
        "training_data_summary": "Fine-tuned from XLS-R-53 multilingual SSL on synthetic vs real speech (ASVspoof2019 eval + held-out modern TTS test)",
        "loaded": _AUDIO_MODEL is not None,
        "enabled": settings.audio_enabled,
        "device": settings.model_device,
        "threshold": settings.audio_threshold,
        "parameter_count": _AUDIO_PARAM_COUNT,
        "load_time_s": _AUDIO_LOAD_TIME_S,
        "error": _AUDIO_LOAD_ERR,
    }


def decode_audio_to_16k_mono(file_path: Path) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Decode WAV, FLAC, OGG, MP3, or M4A to float32 mono @ 16 kHz.
    Returns (mono_16k_array, metadata_dict).
    """
    ext = file_path.suffix.lower().lstrip(".")
    orig_sr = 0
    orig_channels = 1
    try:
        info = sf.info(str(file_path))
        orig_sr = int(info.samplerate)
        orig_channels = int(info.channels)
        data, sr = sf.read(str(file_path), dtype="float32", always_2d=True)
        mono = data.mean(axis=1)
        decoder = "soundfile"
    except Exception:
        # Fallback to bundled imageio-ffmpeg (supports MP3, M4A, AAC, Opus, etc.)
        import imageio_ffmpeg

        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
            tmp_wav = Path(tf.name)
        try:
            proc = subprocess.run(
                [ffmpeg_exe, "-y", "-i", str(file_path), "-ac", "1", "-ar", str(_TARGET_SR), "-f", "wav", str(tmp_wav)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                timeout=60,
            )
            if proc.returncode != 0 or not tmp_wav.exists() or tmp_wav.stat().st_size < 44:
                err_tail = proc.stderr.decode("utf-8", "replace")[-240:]
                raise ValueError(f"Audio decoding failed (corrupted or unsupported codec): {err_tail}")
            info = sf.info(str(tmp_wav))
            orig_sr = int(info.samplerate)
            orig_channels = int(info.channels)
            data, sr = sf.read(str(tmp_wav), dtype="float32", always_2d=True)
            mono = data.mean(axis=1)
            decoder = "ffmpeg"
        finally:
            tmp_wav.unlink(missing_ok=True)

    if mono.size == 0 or not np.all(np.isfinite(mono)):
        raise ValueError("Decoded audio stream is empty or contains invalid samples.")

    if int(sr) != _TARGET_SR:
        g = gcd(int(sr), _TARGET_SR)
        mono = resample_poly(mono, _TARGET_SR // g, int(sr) // g).astype(np.float32)

    duration_s = float(len(mono) / _TARGET_SR)
    return mono.astype(np.float32), {
        "format": ext.upper() or "AUDIO",
        "original_sample_rate": orig_sr,
        "original_channels": orig_channels,
        "analysis_sample_rate": _TARGET_SR,
        "duration_s": round(duration_s, 3),
        "decoder": decoder,
    }


def analyze_speech_activity(wav: np.ndarray, sr: int = _TARGET_SR) -> Dict[str, Any]:
    """
    Lightweight energy + spectral-flatness check to avoid classifying pure silence,
    sine tones, or constant background hum as authentic human speech.
    """
    duration_s = len(wav) / max(sr, 1)
    rms = float(np.sqrt(np.mean(wav ** 2))) if len(wav) else 0.0
    peak = float(np.max(np.abs(wav))) if len(wav) else 0.0

    frame_len = max(1, int(0.03 * sr))  # 30ms frames
    n_frames = len(wav) // frame_len
    if n_frames == 0 or duration_s < 0.5:
        return {
            "has_sufficient_speech": False,
            "reason": "Audio is shorter than 0.5 seconds.",
            "duration_s": round(duration_s, 3),
            "rms": round(rms, 5),
            "peak": round(peak, 5),
            "active_frame_ratio": 0.0,
            "spectral_flatness": 0.0,
        }

    frames = wav[: n_frames * frame_len].reshape(n_frames, frame_len)
    frame_rms = np.sqrt(np.mean(frames ** 2, axis=1))
    energy_thr = max(0.005, float(np.max(frame_rms)) * 0.08)
    active_ratio = float(np.mean(frame_rms >= energy_thr))

    # Hann-windowed spectral flatness & energy variation distinguish speech from pure sine tones / noise
    win = np.hanning(frame_len).astype(np.float32)
    spec = np.abs(np.fft.rfft(frames * win, axis=1)) + 1e-10
    geo_mean = np.exp(np.mean(np.log(spec), axis=1))
    arith_mean = np.mean(spec, axis=1)
    flatness = float(np.median(geo_mean / arith_mean))
    rms_cv = float(np.std(frame_rms) / max(float(np.mean(frame_rms)), 1e-8))

    if rms < 0.004 or peak < 0.01:
        return {
            "has_sufficient_speech": False,
            "reason": "Audio appears silent or near-silent (insufficient signal energy).",
            "duration_s": round(duration_s, 3),
            "rms": round(rms, 5),
            "peak": round(peak, 5),
            "active_frame_ratio": round(active_ratio, 3),
            "spectral_flatness": round(flatness, 4),
            "rms_cv": round(rms_cv, 3),
        }

    if rms_cv < 0.08 and flatness < 0.05:
        return {
            "has_sufficient_speech": False,
            "reason": "Steady pure tone or non-speech signal detected (insufficient speech modulation).",
            "duration_s": round(duration_s, 3),
            "rms": round(rms, 5),
            "peak": round(peak, 5),
            "active_frame_ratio": round(active_ratio, 3),
            "spectral_flatness": round(flatness, 4),
            "rms_cv": round(rms_cv, 3),
        }

    if flatness > 0.72:
        return {
            "has_sufficient_speech": False,
            "reason": "Broadband noise detected (high spectral flatness; insufficient clear speech).",
            "duration_s": round(duration_s, 3),
            "rms": round(rms, 5),
            "peak": round(peak, 5),
            "active_frame_ratio": round(active_ratio, 3),
            "spectral_flatness": round(flatness, 4),
            "rms_cv": round(rms_cv, 3),
        }

    if active_ratio < 0.08:
        return {
            "has_sufficient_speech": False,
            "reason": "Very little active audio detected (<8% active frames).",
            "duration_s": round(duration_s, 3),
            "rms": round(rms, 5),
            "peak": round(peak, 5),
            "active_frame_ratio": round(active_ratio, 3),
            "spectral_flatness": round(flatness, 4),
            "rms_cv": round(rms_cv, 3),
        }

    return {
        "has_sufficient_speech": True,
        "reason": "Sufficient modulated audio energy for speech authenticity analysis.",
        "duration_s": round(duration_s, 3),
        "rms": round(rms, 5),
        "peak": round(peak, 5),
        "active_frame_ratio": round(active_ratio, 3),
        "spectral_flatness": round(flatness, 4),
        "rms_cv": round(rms_cv, 3),
    }


def analyze_audio_domain(wav: np.ndarray, sr: int = _TARGET_SR) -> Dict[str, Any]:
    """
    Estimate whether an audio signal is speech-dominant or heavily mixed with
    background music / sub-bass / cinematic SFX where speech-only anti-spoofing
    detectors (like XLS-R) lose sensitivity.
    """
    if len(wav) < 1024:
        return {
            "domain_classification": "too_short",
            "domain_warning": "Audio too short for reliable acoustic domain profiling.",
            "speech_band_pct": 0.0,
            "low_bass_pct": 0.0,
            "high_sfx_pct": 0.0,
            "centroid_hz": 0.0,
            "bed_floor_ratio": 0.0,
        }
    nperseg = min(1024, max(256, len(wav) // 4))
    f, _t, sxx = spectrogram(wav, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    mag = np.sqrt(np.maximum(sxx, 1e-12))
    centroid = float(np.sum(f[:, None] * mag) / max(np.sum(mag), 1e-9))
    total_e = float(np.sum(sxx)) + 1e-12
    low_pct = float(np.sum(sxx[f < 250])) / total_e * 100.0
    speech_pct = float(np.sum(sxx[(f >= 250) & (f <= 3500)])) / total_e * 100.0
    high_pct = float(np.sum(sxx[f > 3500])) / total_e * 100.0
    zcr = float(np.mean(np.abs(np.diff(np.sign(wav))) > 0))
    flen = max(1, int(0.05 * sr))
    nf = len(wav) // flen
    if nf >= 4:
        frms = np.sqrt(np.mean(wav[: nf * flen].reshape(nf, flen) ** 2, axis=1))
        p10, p90 = float(np.percentile(frms, 10)), float(np.percentile(frms, 90))
        bed_floor = p10 / max(p90, 1e-6)
    else:
        bed_floor = 0.0

    # Mixed music/cinematic soundtrack typically carries >55% sub-250Hz bass/score energy
    # or <35% energy in the 250–3500Hz speech formant core, or a constant high bed floor.
    if speech_pct < 35.0 or low_pct > 55.0 or bed_floor > 0.25:
        dom = "mixed_music_or_sfx"
        warn = (
            f"Heavy non-speech energy detected ({low_pct:.1f}% sub-250 Hz bass/music, "
            f"{speech_pct:.1f}% in 250–3500 Hz speech core). Speech-only XLS-R detector has "
            "reduced sensitivity on cinematic soundtracks, music beds, and SFX mixes."
        )
    else:
        dom = "speech_dominant"
        warn = None

    return {
        "domain_classification": dom,
        "domain_warning": warn,
        "speech_band_pct": round(speech_pct, 1),
        "low_bass_pct": round(low_pct, 1),
        "high_sfx_pct": round(high_pct, 1),
        "centroid_hz": round(centroid, 1),
        "zcr": round(zcr, 4),
        "bed_floor_ratio": round(bed_floor, 3),
    }


def predict_audio_segments(
    wav: np.ndarray,
    sr: int = _TARGET_SR,
    analysis_mode: str = "standard",
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    """
    Run segmented XLS-R inference.
      - standard: non-overlapping 4.0s windows (fast CPU baseline).
      - advanced: overlapping 2.5s windows (1.25s hop, 50% overlap) to catch shorter
                  embedded synthetic speech bursts without diluting over 4s.
    """
    settings = get_settings()
    domain = analyze_audio_domain(wav, sr=sr)
    if not load_audio_model():
        return (
            {
                "task": "audio_deepfake",
                "model_name": "Wav2Vec2-Large XLS-R Audio Deepfake Detector",
                "model_version": settings.audio_dna_version,
                "status": "unavailable",
                "prediction": None,
                "confidence": None,
                "threshold": settings.audio_threshold,
                "inference_duration_ms": None,
                "result_data": {
                    "model_id": settings.audio_model_id,
                    "audio_domain": domain,
                    "error": _AUDIO_LOAD_ERR,
                },
            },
            [],
        )

    import torch

    id2label = {int(k): str(v).lower() for k, v in _AUDIO_MODEL.config.id2label.items()}
    fake_idx = next((i for i, lbl in id2label.items() if "fake" in lbl or "spoof" in lbl), 1)
    if analysis_mode == "advanced":
        seg_s = 2.5
        hop_s = 1.25
    else:
        seg_s = max(1.0, float(settings.audio_segment_seconds))
        hop_s = seg_s

    seg_len = int(seg_s * sr)
    hop_len = int(hop_s * sr)
    total_len = len(wav)
    duration_s = total_len / max(sr, 1)
    thr = settings.audio_threshold
    margin = settings.audio_inconclusive_margin

    segments: List[Dict[str, Any]] = []
    scores: List[float] = []
    latencies: List[float] = []

    cursor = 0
    while cursor < total_len:
        end = min(total_len, cursor + seg_len)
        # Avoid tiny trailing fragment (<0.5s): fold into previous segment if one exists
        if end - cursor < int(0.5 * sr) and segments:
            segments[-1]["end_time_s"] = round(duration_s, 2)
            break
        chunk = wav[cursor:end]
        start_s = cursor / sr
        end_s = end / sr
        chunk_rms = float(np.sqrt(np.mean(chunk ** 2))) if len(chunk) else 0.0

        if chunk_rms < 0.004:
            segments.append({
                "start_time_s": round(start_s, 2),
                "end_time_s": round(end_s, 2),
                "category": "not_analyzed",
                "frame_count": 1,
                "avg_ai_score": None,
                "avg_deepfake_score": None,
                "max_score": None,
                "representative_timestamp_s": round((start_s + end_s) / 2.0, 2),
                "notes": "Silent / low-energy segment skipped.",
            })
            cursor += hop_len
            if end >= total_len:
                break
            continue

        t0 = time.perf_counter()
        inputs = _AUDIO_FE(chunk, sampling_rate=sr, return_tensors="pt", padding=True)
        inputs = {k: v.to(settings.model_device) for k, v in inputs.items()}
        with torch.no_grad():
            logits = _AUDIO_MODEL(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()
        ms = (time.perf_counter() - t0) * 1000.0
        p_fake = float(probs[fake_idx])
        scores.append(p_fake)
        latencies.append(ms)

        if abs(p_fake - thr) <= margin:
            cat = "inconclusive"
        elif p_fake >= thr:
            cat = "ai_generated"
        else:
            cat = "no_anomaly"

        segments.append({
            "start_time_s": round(start_s, 2),
            "end_time_s": round(end_s, 2),
            "category": cat,
            "frame_count": 1,
            "avg_ai_score": round(p_fake, 4),
            "avg_deepfake_score": None,
            "max_score": round(p_fake, 4),
            "representative_timestamp_s": round((start_s + end_s) / 2.0, 2),
            "notes": f"XLS-R ({analysis_mode}, {seg_s:.1f}s window) synthetic score: {p_fake * 100:.1f}%",
        })
        if end >= total_len:
            break
        cursor += hop_len

    if not scores:
        return (
            {
                "task": "audio_deepfake",
                "model_name": "Wav2Vec2-Large XLS-R Audio Deepfake Detector",
                "model_version": settings.audio_dna_version,
                "status": "not_applicable",
                "prediction": "insufficient_speech",
                "confidence": None,
                "threshold": thr,
                "inference_duration_ms": None,
                "result_data": {
                    "model_id": settings.audio_model_id,
                    "audio_domain": domain,
                    "reason": "No segments had sufficient speech energy.",
                },
            },
            segments,
        )

    mean_score = float(np.mean(scores))
    peak_score = float(np.max(scores))
    # Honest domain-aware prediction: never report low score on a heavily mixed music/SFX
    # soundtrack as confident "no_anomaly_detected" — flag out-of-domain uncertainty instead!
    if abs(mean_score - thr) <= margin:
        pred = "inconclusive"
    elif mean_score >= thr:
        pred = "potential_ai_generated"
    elif domain["domain_classification"] == "mixed_music_or_sfx":
        pred = "inconclusive"
    else:
        pred = "no_anomaly_detected"

    return (
        {
            "task": "audio_deepfake",
            "model_name": "Wav2Vec2-Large XLS-R Audio Deepfake Detector",
            "model_version": settings.audio_dna_version,
            "status": "completed",
            "prediction": pred,
            "confidence": round(mean_score, 4),
            "threshold": thr,
            "inference_duration_ms": round(float(np.sum(latencies)), 1),
            "result_data": {
                "model_id": settings.audio_model_id,
                "analysis_mode": analysis_mode,
                "window_seconds": seg_s,
                "hop_seconds": hop_s,
                "audio_domain": domain,
                "domain_warning": domain["domain_warning"],
                "fake_probability": round(mean_score, 4),
                "mean_fake_probability": round(mean_score, 4),
                "max_fake_probability": round(peak_score, 4),
                "segments_analyzed": len(scores),
                "parameter_count": _AUDIO_PARAM_COUNT,
                "id2label": id2label,
                "license": "Apache-2.0",
            },
        },
        segments,
    )


def render_waveform_png(wav: np.ndarray, width: int = 960, height: int = 220) -> bytes:
    """Render a crisp, high-contrast waveform PNG without requiring matplotlib."""
    img = Image.new("RGB", (width, height), (15, 23, 42))
    draw = ImageDraw.Draw(img)
    mid = height // 2
    draw.line([(0, mid), (width, mid)], fill=(51, 65, 85), width=1)

    if len(wav) > 0:
        bucket = max(1, len(wav) // width)
        norm = max(float(np.max(np.abs(wav))), 1e-6)
        amp = (height * 0.43) / norm
        for x in range(width):
            s = x * bucket
            e = min(len(wav), s + bucket)
            if e <= s:
                continue
            seg = wav[s:e]
            lo = int(np.clip(mid - float(np.max(seg)) * amp, 4, height - 4))
            hi = int(np.clip(mid - float(np.min(seg)) * amp, 4, height - 4))
            draw.line([(x, lo), (x, max(lo + 1, hi))], fill=(99, 102, 241), width=1)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def render_spectrogram_png(wav: np.ndarray, sr: int = _TARGET_SR, width: int = 960, height: int = 260) -> bytes:
    """Render a genuine log-magnitude STFT spectrogram PNG via SciPy + Pillow."""
    nperseg = min(512, max(64, len(wav) // 8))
    if len(wav) < 64:
        img = Image.new("RGB", (width, height), (15, 23, 42))
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()

    _f, _t, sxx = spectrogram(wav, fs=sr, nperseg=nperseg, noverlap=nperseg // 2)
    log_s = 10.0 * np.log10(np.maximum(sxx, 1e-12))
    lo = float(np.percentile(log_s, 5))
    hi = float(np.percentile(log_s, 99.5))
    norm = np.clip((log_s - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    norm = np.flipud(norm)  # low freq at bottom, high freq at top

    # Clean perceptual slate->indigo->amber colormap
    r = np.clip(norm * 2.0 - 0.15, 0, 1) * 245 + (1 - norm) * 15
    g = np.clip(np.sin(norm * np.pi) * 0.9, 0, 1) * 180 + norm * 30 + (1 - norm) * 23
    b = np.clip(1.0 - norm * 0.6, 0, 1) * 210 + (1 - norm) * 42
    rgb = np.stack([r, g, b], axis=-1).clip(0, 255).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB").resize((width, height), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()
