"""Client-side document validation aligned with VeriDoc backend upload rules."""

from __future__ import annotations

from pathlib import Path

from frontend.exceptions import FileValidationError

PDF_MAGIC_BYTES = b"%PDF-"
DOCX_MAGIC_BYTES = b"PK\x03\x04"
DOCX_CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
ALLOWED_EXTENSIONS = (".pdf",)
ALLOWED_MIME_TYPES = ("application/pdf", "")
ALLOWED_DOCUMENT_EXTENSIONS = (".pdf", ".docx", ".txt")
ALLOWED_MIME_BY_EXTENSION: dict[str, tuple[str, ...]] = {
    ".pdf": ("application/pdf", ""),
    ".docx": (DOCX_CONTENT_TYPE, "application/octet-stream", ""),
    ".txt": ("text/plain", ""),
}


def validate_document_upload(
    *,
    filename: str,
    content: bytes,
    max_size_bytes: int,
    content_type: str | None = None,
) -> tuple[str, str]:
    """Validate candidate PDF, DOCX, or TXT upload and return (filename, content_type)."""
    cleaned_name = Path(filename.strip()).name if filename else ""
    if not cleaned_name:
        raise FileValidationError(
            "Please select a file with a valid filename.",
            code="INVALID_FILE_TYPE",
        )

    ext = Path(cleaned_name).suffix.lower()
    if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
        raise FileValidationError(
            f"Unsupported file '{cleaned_name}'. Accepted formats: .pdf, .docx, .txt.",
            code="INVALID_FILE_TYPE",
        )

    normalized_mime = (content_type or "").split(";", 1)[0].strip().lower()
    if normalized_mime not in ALLOWED_MIME_BY_EXTENSION[ext]:
        raise FileValidationError(
            f"Unsupported content type '{content_type}' for '{ext}' upload.",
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

    if ext == ".pdf":
        if not content.startswith(PDF_MAGIC_BYTES):
            raise FileValidationError(
                f"File '{cleaned_name}' does not have a valid %PDF- file header.",
                code="INVALID_PDF_HEADER",
            )
        return cleaned_name, "application/pdf"

    if ext == ".docx":
        if not content.startswith(DOCX_MAGIC_BYTES):
            raise FileValidationError(
                f"File '{cleaned_name}' does not have a valid DOCX archive header.",
                code="INVALID_DOCX",
            )
        return cleaned_name, DOCX_CONTENT_TYPE

    if b"\x00" in content:
        raise FileValidationError(
            f"File '{cleaned_name}' appears to contain binary data.",
            code="INVALID_TXT",
        )
    return cleaned_name, "text/plain"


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
