"""Pure display and metric formatting helpers for the VeriDoc frontend."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from frontend.models import DocumentModel, DocumentStatus

STATUS_BADGE_MAP: dict[str, tuple[str, str]] = {
    "QUEUED": ("Queued", "info"),
    "PROCESSING": ("Processing", "warning"),
    "COMPLETED": ("Completed", "success"),
    "FAILED": ("Failed", "error"),
    "RUNNING": ("Running", "warning"),
    "ANSWERED": ("Answered", "success"),
    "INSUFFICIENT_EVIDENCE": ("Abstained", "warning"),
}


def format_file_size(size_bytes: int | None) -> str:
    """Format byte count into human-readable B / KB / MB string."""
    if size_bytes is None or size_bytes < 0:
        return "—"
    if size_bytes < 1024:
        return f"{size_bytes} B"
    if size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    return f"{size_bytes / (1024 * 1024):.2f} MB"


def format_timestamp(value: datetime | None) -> str:
    """Format UTC or aware datetimes cleanly for UI tables and detail cards."""
    if value is None:
        return "—"
    return value.strftime("%Y-%m-%d %H:%M:%S UTC")


def format_optional_float(value: Any, *, digits: int = 4, percentage: bool = False) -> str:
    """Format an optional numeric metric cleanly without fabricating zero."""
    if value is None or not isinstance(value, int | float) or isinstance(value, bool):
        return "Not measured"
    if percentage:
        return f"{float(value) * 100:.1f}%"
    return f"{float(value):.{digits}f}"


def get_status_label_and_tone(status: str) -> tuple[str, str]:
    """Map raw backend status strings to consistent display labels and tones."""
    normalized = str(status).strip().upper()
    return STATUS_BADGE_MAP.get(normalized, (normalized or "Unknown", "info"))


def summarize_document_counts(documents: list[DocumentModel]) -> dict[str, int]:
    """Compute per-status document counts strictly from returned API items."""
    counts = {
        "total": len(documents),
        DocumentStatus.QUEUED.value: 0,
        DocumentStatus.PROCESSING.value: 0,
        DocumentStatus.COMPLETED.value: 0,
        DocumentStatus.FAILED.value: 0,
    }
    for doc in documents:
        key = doc.status.value
        counts[key] = counts.get(key, 0) + 1
    return counts


def has_complete_citation_metadata(citation: Any) -> bool:
    """Verify whether a citation object provides full source provenance fields."""
    filename = getattr(citation, "filename", None)
    page_number = getattr(citation, "page_number", None)
    quoted_text = getattr(citation, "quoted_text", None)
    return (
        isinstance(filename, str)
        and bool(filename.strip())
        and isinstance(page_number, int)
        and page_number >= 1
        and isinstance(quoted_text, str)
        and bool(quoted_text.strip())
    )
