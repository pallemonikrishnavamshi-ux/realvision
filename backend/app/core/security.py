"""Security helpers: workspace isolation, file validation, path traversal defense."""

import hashlib
import hmac
import re
import uuid
from pathlib import Path
from typing import Optional, Tuple

from fastapi import HTTPException, Request, Response, status

from app.core.config import get_settings

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
ALLOWED_IMAGE_MIMES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
}

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}
ALLOWED_AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".m4a", ".ogg"}
ALLOWED_VIDEO_MIMES = {
    "video/mp4",
    "video/quicktime",
    "video/x-msvideo",
    "video/x-matroska",
    "video/webm",
    "application/octet-stream",  # some browsers omit exact video MIME
}

_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_WORKSPACE_ID_RE = re.compile(r"^[a-f0-9]{32}$")


def sanitize_filename(filename: str) -> str:
    base = Path(filename or "upload").name
    cleaned = _SAFE_NAME_RE.sub("_", base).strip("._")
    return (cleaned or "upload")[:120]


def generate_safe_storage_name(original_filename: str, suffix_override: Optional[str] = None) -> str:
    ext = (suffix_override or Path(original_filename).suffix).lower()
    if not re.match(r"^\.[a-z0-9]{1,8}$", ext):
        ext = ".bin"
    return f"{uuid.uuid4().hex}{ext}"


def resolve_safe_path(base_dir: Path, relative_path: str) -> Path:
    base = base_dir.resolve()
    candidate = (base / relative_path).resolve()
    if not str(candidate).startswith(str(base)):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid storage path reference.",
        )
    return candidate


def verify_image_signature(data: bytes) -> Optional[str]:
    if len(data) < 12:
        return None
    if data.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"BM"):
        return "bmp"
    return None


def verify_video_signature(data: bytes) -> Optional[str]:
    if len(data) < 12:
        return None
    # MP4 / MOV ISO Base Media File Format: 'ftyp' at bytes 4..8
    if data[4:8] == b"ftyp":
        return "mp4"
    # AVI: RIFF....AVI 
    if data.startswith(b"RIFF") and data[8:12] == b"AVI ":
        return "avi"
    # MKV / WebM: EBML magic
    if data.startswith(b"\x1a\x45\xdf\xa3"):
        return "ebml"
    return None


def verify_audio_signature(data: bytes) -> Optional[str]:
    if len(data) < 12:
        return None
    if data.startswith(b"RIFF") and data[8:12] == b"WAVE":
        return "wav"
    if data.startswith(b"fLaC"):
        return "flac"
    if data.startswith(b"OggS"):
        return "ogg"
    if data.startswith(b"ID3"):
        return "mp3"
    # MPEG Audio Frame Sync (0xFF followed by 0xE0..0xFF)
    if data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        return "mp3"
    # M4A / AAC inside ISO BMFF container
    if data[4:8] == b"ftyp":
        return "m4a"
    return None


def _sign_workspace(workspace_id: str) -> str:
    settings = get_settings()
    sig = hmac.new(
        settings.secret_key.encode("utf-8"),
        workspace_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:24]
    return f"{workspace_id}.{sig}"


def _verify_workspace_token(token: Optional[str]) -> Optional[str]:
    if not token or "." not in token:
        return None
    parts = token.split(".", 1)
    if len(parts) != 2:
        return None
    workspace_id, provided_sig = parts
    if not _WORKSPACE_ID_RE.match(workspace_id):
        return None
    expected = _sign_workspace(workspace_id).split(".", 1)[1]
    if hmac.compare_digest(provided_sig, expected):
        return workspace_id
    return None


def get_or_create_workspace_id(request: Request, response: Response) -> Tuple[str, bool]:
    """
    Returns (workspace_id, created).
    Uses a signed HTTP-only cookie for secure anonymous workspace isolation.
    Also accepts a valid signed header for automated testing/API clients.
    """
    settings = get_settings()
    token = request.cookies.get(settings.workspace_cookie_name)
    workspace_id = _verify_workspace_token(token)
    if workspace_id:
        response.headers[settings.workspace_header_name] = token
        return workspace_id, False

    hdr = request.headers.get(settings.workspace_header_name)
    workspace_id = _verify_workspace_token(hdr)
    if workspace_id:
        response.headers[settings.workspace_header_name] = hdr
        return workspace_id, False

    # Also allow an explicit client-generated 32-hex workspace id header signed on first response
    # only if no cookie exists? Better: always issue a cryptographically signed cookie.
    workspace_id = uuid.uuid4().hex
    signed = _sign_workspace(workspace_id)
    samesite_val = settings.workspace_cookie_samesite.lower()
    if samesite_val not in ("lax", "strict", "none"):
        samesite_val = "lax"
    # Browsers require Secure=True when SameSite=None
    secure_val = settings.workspace_cookie_secure or (samesite_val == "none")

    response.set_cookie(
        key=settings.workspace_cookie_name,
        value=signed,
        httponly=True,
        samesite=samesite_val,
        secure=secure_val,
        max_age=60 * 60 * 24 * 30,  # 30 days
        path="/",
    )
    response.headers[settings.workspace_header_name] = signed
    return workspace_id, True


def require_workspace_id(request: Request, allow_query: bool = False) -> Optional[str]:
    """Extract a verified workspace_id without minting a new one."""
    settings = get_settings()
    token = request.cookies.get(settings.workspace_cookie_name)
    ws = _verify_workspace_token(token)
    if ws:
        return ws
    hdr = request.headers.get(settings.workspace_header_name)
    ws = _verify_workspace_token(hdr)
    if ws:
        return ws
    if allow_query:
        qtok = request.query_params.get("ws")
        return _verify_workspace_token(qtok)
    return None
