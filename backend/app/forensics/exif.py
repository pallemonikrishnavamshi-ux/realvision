"""Privacy-safe EXIF metadata extraction and forensic summary."""

from typing import Any, Dict, List, Tuple

from PIL import ExifTags, Image

# Explicitly excluded to avoid exposing sensitive geolocation metadata
_SENSITIVE_TAGS = {"GPSInfo", "MakerNote", "UserComment"}

_EDITING_SOFTWARE_KEYWORDS = (
    "photoshop",
    "gimp",
    "lightroom",
    "canva",
    "pixlr",
    "affinity",
    "midjourney",
    "stable diffusion",
    "automatic1111",
    "comfyui",
    "dall-e",
    "firefly",
    "adobe",
    "paint.net",
    "snapseed",
    "facetune",
)


def _safe_str(value: Any, max_len: int = 160) -> str:
    if isinstance(value, bytes):
        try:
            text = value.decode("utf-8", errors="replace")
        except Exception:
            return f"<binary {len(value)} bytes>"
    else:
        text = str(value)
    text = text.replace("\x00", "").strip()
    return text[:max_len]


def extract_exif(image: Image.Image, file_size_bytes: int = 0) -> Tuple[Dict[str, Any], str]:
    """
    Extracts non-sensitive EXIF metadata from an image while redacting GPS/location tags.
    Never flags missing EXIF as proof of manipulation.
    """
    width, height = image.size
    fmt = (image.format or "unknown").upper()
    mode = image.mode

    parsed: Dict[str, str] = {}
    has_gps_removed = False
    tag_count = 0

    try:
        exif = image.getexif()
        if exif:
            for tag_id, raw_val in exif.items():
                tag_name = ExifTags.TAGS.get(tag_id, f"Tag_{tag_id}")
                if tag_name in _SENSITIVE_TAGS:
                    if tag_name == "GPSInfo":
                        has_gps_removed = True
                    continue
                tag_count += 1
                if tag_name in {
                    "Make",
                    "Model",
                    "Software",
                    "DateTime",
                    "DateTimeOriginal",
                    "DateTimeDigitized",
                    "Orientation",
                    "ColorSpace",
                    "XResolution",
                    "YResolution",
                    "ExposureTime",
                    "FNumber",
                    "ISOSpeedRatings",
                    "FocalLength",
                    "Artist",
                }:
                    parsed[tag_name] = _safe_str(raw_val)
    except Exception:
        parsed = {}

    software = parsed.get("Software", "")
    matched_tools: List[str] = []
    if software:
        lower_sw = software.lower()
        for kw in _EDITING_SOFTWARE_KEYWORDS:
            if kw in lower_sw:
                matched_tools.append(kw.title())

    has_camera_info = bool(parsed.get("Make") or parsed.get("Model"))
    measurements: Dict[str, Any] = {
        "format": fmt,
        "dimensions": f"{width}x{height}",
        "width": width,
        "height": height,
        "color_mode": mode,
        "file_size_bytes": file_size_bytes,
        "exif_present": tag_count > 0,
        "exif_tag_count": tag_count,
        "gps_metadata_redacted": has_gps_removed,
        "camera_make": parsed.get("Make") or None,
        "camera_model": parsed.get("Model") or None,
        "software": software or None,
        "capture_date": parsed.get("DateTimeOriginal") or parsed.get("DateTime") or None,
        "orientation": parsed.get("Orientation") or None,
        "matched_editing_software": matched_tools,
        "has_camera_info": has_camera_info,
        "fields": parsed,
    }

    if tag_count == 0:
        explanation = (
            f"{fmt} image ({width}×{height}, mode {mode}). No EXIF metadata was found. "
            "Missing metadata is very common on messaging apps, social platforms, screenshots, "
            "and PNG exports—it does NOT indicate that an image is manipulated or AI-generated."
        )
    else:
        details = []
        if has_camera_info:
            cam = f"{parsed.get('Make', '')} {parsed.get('Model', '')}".strip()
            details.append(f"camera '{cam}'")
        if parsed.get("DateTimeOriginal") or parsed.get("DateTime"):
            details.append(f"timestamp '{parsed.get('DateTimeOriginal') or parsed.get('DateTime')}'")
        if software:
            details.append(f"software '{software}'")
        if has_gps_removed:
            details.append("GPS location metadata present and redacted for privacy")

        sw_note = ""
        if matched_tools:
            sw_note = (
                f" The software tag references {', '.join(matched_tools)}, which indicates "
                "post-processing or editing tool involvement (though not necessarily deceptive manipulation)."
            )
        joined = ", ".join(details) if details else f"{tag_count} standard metadata tag(s)"
        explanation = (
            f"{fmt} image ({width}×{height}) contains {tag_count} EXIF tag(s), including {joined}.{sw_note} "
            "Note that EXIF metadata can be easily stripped, copied, or forged and should never be treated as conclusive proof."
        )

    return measurements, explanation
