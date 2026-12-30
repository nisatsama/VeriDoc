"""Security helpers for filename sanitization, path traversal, and archive safety."""

import re
from pathlib import Path, PurePosixPath
from zipfile import BadZipFile, ZipFile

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


def validate_docx_archive_safety(
    file_path: Path,
    *,
    max_uncompressed_bytes: int = 100 * 1024 * 1024,
    max_compression_ratio: int = 100,
    max_entries: int = 1000,
) -> None:
    """Guard against DOCX zip bombs, excessive entries, and zip-slip member paths."""
    try:
        with ZipFile(file_path, "r") as archive:
            infos = archive.infolist()
    except (BadZipFile, OSError, ValueError) as exc:
        raise BadRequestError(
            "Uploaded DOCX archive is invalid or corrupted.",
            code=ErrorCode.INVALID_DOCX,
        ) from exc

    if len(infos) > max_entries:
        raise BadRequestError(
            f"DOCX archive contains too many entries ({len(infos)} > {max_entries}).",
            code=ErrorCode.UNSAFE_FILE,
        )

    total_uncompressed = 0
    total_compressed = 0
    for info in infos:
        normalized_name = info.filename.replace("\\", "/")
        member_path = PurePosixPath(normalized_name)
        if member_path.is_absolute() or ".." in member_path.parts:
            raise BadRequestError(
                "DOCX archive contains unsafe member path.",
                code=ErrorCode.UNSAFE_FILE,
            )
        total_uncompressed += max(0, info.file_size)
        total_compressed += max(0, info.compress_size)
        if total_uncompressed > max_uncompressed_bytes:
            raise BadRequestError(
                "DOCX uncompressed content exceeds the maximum allowed safety limit.",
                code=ErrorCode.UNSAFE_FILE,
            )

    if total_compressed > 0 and (total_uncompressed / total_compressed) > max_compression_ratio:
        raise BadRequestError(
            "DOCX compression ratio exceeds the maximum allowed safety limit.",
            code=ErrorCode.UNSAFE_FILE,
        )
