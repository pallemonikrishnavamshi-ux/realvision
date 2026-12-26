"""Display title normalization, duplicate checking, and suggestion utilities."""

import re
from typing import List, Optional, Set

from sqlalchemy.orm import Session

from app.database.models import AnalysisSession

MAX_TITLE_LENGTH = 200
_WHITESPACE_RE = re.compile(r"\s+")
_NUMERIC_SUFFIX_RE = re.compile(r"\s*\(\d+\)\s*$")
_REV_SUFFIX_RE = re.compile(r"\s*\(Rev\s+\d+\)\s*$", re.IGNORECASE)

DUPLICATE_TITLE_MESSAGE = (
    "An analysis with this name already exists. Choose another name or use a suggested name."
)


def clean_display_title(raw: str, fallback: str = "Untitled Analysis") -> str:
    """Collapse internal whitespace, trim, and clamp to MAX_TITLE_LENGTH."""
    cleaned = _WHITESPACE_RE.sub(" ", (raw or "").strip())
    if not cleaned:
        cleaned = fallback
    return cleaned[:MAX_TITLE_LENGTH].strip()


def normalize_title(raw: str) -> str:
    """Case-insensitive whitespace-normalized key for uniqueness enforcement."""
    return _WHITESPACE_RE.sub(" ", (raw or "").strip()).lower()[:220]


def strip_auto_suffix(title: str) -> str:
    """Remove trailing `(2)` or `(Rev 2)` suffixes to find a clean stem for suggestions."""
    base = _REV_SUFFIX_RE.sub("", _WHITESPACE_RE.sub(" ", (title or "").strip()))
    base = _NUMERIC_SUFFIX_RE.sub("", base).strip()
    return base or "Analysis"


def get_existing_norm_titles(
    db: Session,
    workspace_id: str,
    exclude_id: Optional[str] = None,
) -> Set[str]:
    q = db.query(AnalysisSession.id, AnalysisSession.title, AnalysisSession.normalized_title).filter(
        AnalysisSession.workspace_id == workspace_id
    )
    existing: Set[str] = set()
    for row_id, row_title, row_norm in q.all():
        if exclude_id and row_id == exclude_id:
            continue
        key = row_norm if row_norm else normalize_title(row_title or "")
        if key:
            existing.add(key)
    return existing


def suggest_available_titles(
    base_title: str,
    media_type: str,
    existing_norm: Set[str],
    limit: int = 5,
) -> List[str]:
    """Generate dynamic, currently-available title suggestions for a workspace."""
    stem = strip_auto_suffix(base_title)[:175]
    suggestions: List[str] = []
    seen: Set[str] = set()

    def _try(candidate: str) -> None:
        c = clean_display_title(candidate)
        n = normalize_title(c)
        if n and n not in existing_norm and n not in seen and len(suggestions) < limit:
            seen.add(n)
            suggestions.append(c)

    # First numeric suffixes: e.g. "College Test (2)", "College Test (3)"
    for i in range(2, 50):
        _try(f"{stem} ({i})")
        if len(suggestions) >= 2:
            break

    # Media-type qualified suggestions (current media type first)
    ordered_types = [media_type] + [t for t in ("video", "image", "audio") if t != media_type]
    for mt in ordered_types:
        if mt in ("image", "video", "audio"):
            _try(f"{stem} - {mt.capitalize()}")

    # Fill up with higher numeric suffixes if needed
    for i in range(3, 100):
        if len(suggestions) >= limit:
            break
        _try(f"{stem} ({i})")

    return suggestions


def next_auto_title(base_title: str, existing_norm: Set[str]) -> str:
    """Return `base_title` if free, otherwise append the next available numeric suffix."""
    cleaned = clean_display_title(base_title)
    if normalize_title(cleaned) not in existing_norm:
        return cleaned
    stem = strip_auto_suffix(cleaned)[:185]
    for i in range(2, 10000):
        candidate = clean_display_title(f"{stem} ({i})")
        if normalize_title(candidate) not in existing_norm:
            return candidate
    return clean_display_title(f"{stem} (copy)")


def next_revision_title(root_title: str, revision_number: int, existing_norm: Set[str]) -> str:
    """Generate a clean unique title for a re-analysis revision."""
    stem = strip_auto_suffix(root_title)[:180]
    candidate = clean_display_title(f"{stem} (Rev {revision_number})")
    if normalize_title(candidate) not in existing_norm:
        return candidate
    return next_auto_title(candidate, existing_norm)
