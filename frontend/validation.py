"""Client-side PDF validation aligned with VeriDoc backend upload rules."""

from __future__ import annotations

from pathlib import Path

from frontend.exceptions import FileValidationError

PDF_MAGIC_BYTES = b"%PDF-"
ALLOWED_EXTENSIONS = (".pdf",)
ALLOWED_MIME_TYPES = ("application/pdf", "")


def validate_pdf_upload(
    *,
    filename: str,
    content: bytes,
    max_size_bytes: int,
    content_type: str | None = "application/pdf",
) -> str:
    """Validate candidate upload bytes and filename before submitting to the backend.

    Returns the sanitized leaf filename when valid, or raises FileValidationError.
    """
    cleaned_name = Path(filename.strip()).name if filename else ""
    if not cleaned_name:
        raise FileValidationError(
            "Please select a PDF file with a valid filename.",
            code="INVALID_FILE_TYPE",
        )

    if not cleaned_name.lower().endswith(ALLOWED_EXTENSIONS):
        raise FileValidationError(
            f"Unsupported file '{cleaned_name}'. Only .pdf documents are accepted.",
            code="INVALID_FILE_TYPE",
        )

    normalized_mime = (content_type or "").split(";", 1)[0].strip().lower()
    if normalized_mime not in ALLOWED_MIME_TYPES:
        raise FileValidationError(
            f"Unsupported content type '{content_type}'. Expected application/pdf.",
            code="INVALID_FILE_TYPE",
        )

    if not content:
        raise FileValidationError(
            f"File '{cleaned_name}' is empty (0 bytes).",
            code="EMPTY_FILE",
        )

    if len(content) > max_size_bytes:
        max_mb = max_size_bytes / (1024 * 1024)
        raise FileValidationError(
            f"File '{cleaned_name}' exceeds the maximum upload limit ({max_mb:.0f} MB).",
            code="FILE_TOO_LARGE",
        )

    if not content.startswith(PDF_MAGIC_BYTES):
        raise FileValidationError(
            f"File '{cleaned_name}' does not have a valid %PDF- file header.",
            code="INVALID_PDF_HEADER",
        )

    return cleaned_name
