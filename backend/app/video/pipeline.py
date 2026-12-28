"""Video analysis pipeline: frame sampling, inference, temporal interval aggregation."""

import io
import logging
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)


def inspect_video_metadata(video_path: Path) -> Dict[str, Any]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not decode the uploaded video file. It may be corrupted or use an unsupported codec.")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if width <= 0 or height <= 0:
            raise ValueError("Video stream contains invalid frame dimensions.")

        duration_s = (frame_count / fps) if (fps > 0 and frame_count > 0) else 0.0
        # Fallback: verify at least one frame reads cleanly
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError("Video file contains no decodable frames.")

        # If metadata duration was missing, count frames with a safe cap
        if duration_s <= 0:
            if fps <= 0:
                fps = 25.0
            n = 1
            while n < 3000:
                ok, _ = cap.read()
                if not ok:
                    break
                n += 1
            frame_count = n
            duration_s = n / fps

        return {
            "width": width,
            "height": height,
            "fps": round(fps, 3),
            "total_frames": frame_count,
            "duration_s": round(duration_s, 3),
        }
    finally:
        cap.release()


def sample_video_frames(
    video_path: Path,
    sample_fps: float = 1.0,
    max_frames: int = 60,
) -> List[Tuple[float, Image.Image]]:
    """
    Extracts RGB PIL frames at approximately `sample_fps` with accurate timestamps.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Failed to open video for frame extraction.")
    frames: List[Tuple[float, Image.Image]] = []
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)
        if fps <= 0:
            fps = 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        duration_s = (total_frames / fps) if total_frames > 0 else 0.0

        step_s = 1.0 / max(0.1, sample_fps)
        timestamps: List[float] = []
        t = 0.0
        if duration_s > 0:
            while t < duration_s and len(timestamps) < max_frames:
                timestamps.append(round(t, 2))
                t += step_s
            if not timestamps:
                timestamps = [0.0]
        else:
            timestamps = [round(i * step_s, 2) for i in range(max_frames)]

        for ts in timestamps:
            cap.set(cv2.CAP_PROP_POS_MSEC, ts * 1000.0)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                if duration_s <= 0:
                    break
                continue
            # Use actual decoded timestamp when available
            actual_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or (ts * 1000.0))
            actual_s = round(max(ts, actual_ms / 1000.0) if abs(actual_ms / 1000.0 - ts) < 1.5 else ts, 2)
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)
            # Keep frame memory reasonable (max side 960)
            if max(img.size) > 960:
                img.thumbnail((960, 960), Image.Resampling.LANCZOS)
            frames.append((actual_s, img))
    finally:
        cap.release()

    if not frames:
        raise ValueError("No frames could be extracted from the uploaded video.")
    return frames


def extract_frame_at_timestamp(video_path: Path, timestamp_s: float, max_side: int = 1280) -> Optional[Image.Image]:
    """Extract a single frame near `timestamp_s` (preserving higher resolution for secondary face verification)."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, timestamp_s) * 1000.0)
        ok, bgr = cap.read()
        if not ok or bgr is None:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        if max(img.size) > max_side:
            img.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
        return img
    finally:
        cap.release()


def encode_thumbnail_jpeg(image: Image.Image, max_width: int = 480, quality: int = 82) -> bytes:
    thumb = image.convert("RGB").copy()
    if thumb.width > max_width:
        ratio = max_width / float(thumb.width)
        thumb = thumb.resize((max_width, max(1, int(thumb.height * ratio))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=quality, optimize=True)
    return buf.getvalue()


def detect_scene_boundaries(
    frames: List[Tuple[float, Image.Image]],
    threshold: float = 28.0,
) -> List[float]:
    """
    Lightweight HSV histogram distance scene-change detector across sampled frames.
    Returns timestamps where a visual scene cut likely occurred (always includes first frame).
    """
    if not frames:
        return []
    boundaries: List[float] = [frames[0][0]]
    prev_hist = None
    for ts, img in frames:
        small = np.asarray(img.convert("RGB").resize((160, 90)))
        hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [24, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, alpha=1.0, beta=0.0, norm_type=cv2.NORM_L1)
        if prev_hist is not None:
            # Bhattacharyya distance scaled to 0..100 for intuitive threshold comparison
            dist = float(cv2.compareHist(prev_hist, hist, cv2.HISTCMP_BHATTACHARYYA)) * 100.0
            if dist >= threshold:
                boundaries.append(ts)
        prev_hist = hist
    return boundaries


def classify_frame_category(
    ai_res: Dict[str, Any],
    df_res: Dict[str, Any],
) -> Tuple[str, Optional[float], Optional[float]]:
    """
    Maps independent frame-level model predictions into a timeline display category.
    Returns (category, ai_fake_prob, df_fake_prob).
    """
    ai_ok = ai_res.get("status") == "completed"
    df_ok = df_res.get("status") == "completed"

    ai_score = float(ai_res["result_data"]["fake_probability"]) if ai_ok else None
    df_score = float(df_res["result_data"]["fake_probability"]) if df_ok else None

    if not ai_ok and not df_ok:
        return "not_analyzed", ai_score, df_score

    ai_pred = ai_res.get("prediction") if ai_ok else None
    df_pred = df_res.get("prediction") if df_ok else None

    if df_pred == "potential_facial_manipulation":
        return "facial_manipulation", ai_score, df_score
    if ai_pred == "potential_ai_generated":
        return "ai_generated", ai_score, df_score
    if ai_pred == "inconclusive" or df_pred == "inconclusive":
        return "inconclusive", ai_score, df_score
    return "no_anomaly", ai_score, df_score


def aggregate_segments(
    frame_records: List[Dict[str, Any]],
    duration_s: float,
    step_s: float,
) -> List[Dict[str, Any]]:
    """
    Groups consecutive sampled frames sharing the same category into estimated
    temporal intervals. Clearly states interval boundaries are approximate
    based on sampling rate.
    """
    if not frame_records:
        return []

    segments: List[Dict[str, Any]] = []
    cur_cat = frame_records[0]["category"]
    group: List[Dict[str, Any]] = [frame_records[0]]

    def _flush(grp: List[Dict[str, Any]], cat: str, next_start: Optional[float]) -> None:
        start_t = float(grp[0]["timestamp_s"])
        last_t = float(grp[-1]["timestamp_s"])
        end_t = next_start if next_start is not None else min(duration_s, last_t + step_s)
        if end_t <= start_t:
            end_t = start_t + min(step_s, 1.0)

        ai_vals = [f["ai_score"] for f in grp if f["ai_score"] is not None]
        df_vals = [f["df_score"] for f in grp if f["df_score"] is not None]
        avg_ai = round(float(np.mean(ai_vals)), 4) if ai_vals else None
        avg_df = round(float(np.mean(df_vals)), 4) if df_vals else None

        # Choose peak representative frame for suspicious / inconclusive segments
        def _rank(f: Dict[str, Any]) -> float:
            if cat == "facial_manipulation":
                return f["df_score"] if f["df_score"] is not None else -1.0
            if cat == "ai_generated":
                return f["ai_score"] if f["ai_score"] is not None else -1.0
            return max(f["ai_score"] or 0.0, f["df_score"] or 0.0)

        rep = max(grp, key=_rank)
        max_sc = max(
            [v for v in (rep.get("ai_score"), rep.get("df_score")) if v is not None],
            default=None,
        )

        label_map = {
            "no_anomaly": "No strong anomaly detected in sampled frames.",
            "ai_generated": "Sampled frame(s) flagged as potentially AI-generated.",
            "facial_manipulation": "Sampled frame(s) flagged for potential facial manipulation.",
            "inconclusive": "Sampled frame score(s) near decision threshold (inconclusive).",
            "not_analyzed": "Model inference was unavailable for sampled frame(s).",
        }
        segments.append(
            {
                "start_time_s": round(start_t, 2),
                "end_time_s": round(end_t, 2),
                "category": cat,
                "frame_count": len(grp),
                "avg_ai_score": avg_ai,
                "avg_deepfake_score": avg_df,
                "max_score": round(float(max_sc), 4) if max_sc is not None else None,
                "representative_timestamp_s": rep["timestamp_s"],
                "representative_frame_key": rep.get("frame_key"),
                "representative_heatmap_key": rep.get("heatmap_key"),
                "notes": (
                    f"{label_map.get(cat, '')} Approximate interval derived from "
                    f"{len(grp)} sampled frame(s); unsampled intermediate frames were not evaluated."
                ),
            }
        )

    for rec in frame_records[1:]:
        if rec["category"] == cur_cat:
            group.append(rec)
        else:
            _flush(group, cur_cat, float(rec["timestamp_s"]))
            cur_cat = rec["category"]
            group = [rec]
    _flush(group, cur_cat, None)
    return segments


def probe_and_extract_audio(video_path: Path, out_wav_path: Path) -> Dict[str, Any]:
    """
    Inspect the default embedded audio stream of a video and extract it as 16 kHz mono WAV
    via bundled `imageio-ffmpeg` while preserving timing offset relative to the video.
    Never raises on missing/corrupted audio — returns structured status dict instead.
    """
    import re
    import subprocess

    try:
        import imageio_ffmpeg
        ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        return {"has_audio": False, "status": "error", "reason": f"FFmpeg unavailable: {exc}"}

    try:
        probe = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-i", str(video_path)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=25,
        )
        stderr_txt = probe.stderr.decode("utf-8", "replace")
    except Exception as exc:
        return {"has_audio": False, "status": "error", "reason": f"Stream probe failed: {exc}"}

    # Parse all audio streams so we identify the default stream explicitly
    stream_lines = re.findall(r"Stream #(\d+:\d+).*?: Audio: ([^\r\n]+)", stderr_txt)
    if not stream_lines:
        return {
            "has_audio": False,
            "status": "no_audio_track",
            "reason": "No embedded audio track was detected in this video file.",
            "stream_count": 0,
        }

    default_id, default_desc = stream_lines[0]
    try:
        ext_proc = subprocess.run(
            [
                ffmpeg_exe,
                "-y",
                "-hide_banner",
                "-i",
                str(video_path),
                "-map",
                "0:a:0",
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "wav",
                str(out_wav_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            timeout=60,
        )
        if ext_proc.returncode != 0 or not out_wav_path.exists() or out_wav_path.stat().st_size < 44:
            err_tail = ext_proc.stderr.decode("utf-8", "replace")[-220:]
            return {
                "has_audio": True,
                "status": "error",
                "stream_id": default_id,
                "stream_info": default_desc,
                "stream_count": len(stream_lines),
                "reason": f"Failed to decode embedded audio stream: {err_tail}",
            }
    except Exception as exc:
        return {
            "has_audio": True,
            "status": "error",
            "stream_id": default_id,
            "stream_info": default_desc,
            "stream_count": len(stream_lines),
            "reason": f"Audio extraction error: {exc}",
        }

    return {
        "has_audio": True,
        "status": "extracted",
        "stream_id": default_id,
        "stream_info": default_desc,
        "stream_count": len(stream_lines),
    }
