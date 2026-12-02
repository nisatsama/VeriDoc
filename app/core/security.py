"""Security helpers for filename sanitization and path-traversal protection."""

import re
from pathlib import Path

from app.core.constants import ErrorCode
from app.core.exceptions import BadRequestError

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]")


def sanitize_filename(raw_filename: str | None) -> str:
    """Strip directory components and control characters from a client filename."""
    if not raw_filename:
        return "document.pdf"
    base_name = Path(raw_filename.replace("\\", "/")).name
    cleaned = _CONTROL_CHARS_RE.sub("", base_name).strip()
    if not cleaned:
        return "document.pdf"
    return cleaned[:255]


def resolve_safe_storage_path(storage_root: Path, storage_key: str) -> Path:
    """Resolve a storage key inside storage_root while blocking path traversal."""
    root_resolved = storage_root.resolve()
    candidate = (root_resolved / storage_key).resolve()
    if not candidate.is_relative_to(root_resolved) or candidate == root_resolved:
        raise BadRequestError("Invalid storage key path.", code=ErrorCode.BAD_REQUEST)
    return candidate
