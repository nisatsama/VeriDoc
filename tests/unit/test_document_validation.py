"""Unit tests for PDF upload validation, filename sanitization, and storage path guards."""

import hashlib
import io
from pathlib import Path

import pytest
from app.core.constants import ErrorCode
from app.core.exceptions import BadRequestError, PayloadTooLargeError
from app.services.document_service import (
    read_and_validate_pdf,
    resolve_safe_storage_path,
    sanitize_filename,
)
from fastapi import UploadFile
from starlette.datastructures import Headers


def _make_upload_file(
    filename: str,
    content: bytes,
    content_type: str = "application/pdf",
) -> UploadFile:
    """Construct an in-memory FastAPI UploadFile for unit testing."""
    return UploadFile(
        file=io.BytesIO(content),
        filename=filename,
        headers=Headers({"content-type": content_type}),
    )


@pytest.mark.unit
def test_sanitize_filename_strips_paths_and_control_chars() -> None:
    """Path components and control characters are stripped from filenames."""
    assert sanitize_filename("../../secret/policy.pdf") == "policy.pdf"
    assert sanitize_filename("C:\\fakepath\\hr\x00_guide.pdf") == "hr_guide.pdf"
    assert sanitize_filename("   \x07  ") == "document.pdf"
    assert sanitize_filename(None) == "document.pdf"


@pytest.mark.unit
def test_resolve_safe_storage_path_blocks_traversal(tmp_path: Path) -> None:
    """Path traversal attempts outside storage_root raise BadRequestError."""
    valid = resolve_safe_storage_path(tmp_path, "abc.pdf")
    assert valid == (tmp_path / "abc.pdf").resolve()

    with pytest.raises(BadRequestError):
        resolve_safe_storage_path(tmp_path, "../escape.pdf")

    with pytest.raises(BadRequestError):
        resolve_safe_storage_path(tmp_path, ".")


@pytest.mark.unit
async def test_read_and_validate_pdf_accepts_valid_pdf() -> None:
    """Valid PDF bytes pass all checks and produce expected SHA-256 checksum."""
    payload = b"%PDF-1.7\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF"
    upload = _make_upload_file("../hr_policy.pdf", payload, "application/pdf; charset=utf-8")

    filename, data, checksum, content_type = await read_and_validate_pdf(
        upload,
        max_size_bytes=1024,
    )

    assert filename == "hr_policy.pdf"
    assert data == payload
    assert checksum == hashlib.sha256(payload).hexdigest()
    assert content_type == "application/pdf"


@pytest.mark.unit
async def test_read_and_validate_pdf_rejects_non_pdf_extension() -> None:
    """Non-.pdf filenames fail with INVALID_FILE_TYPE."""
    upload = _make_upload_file("notes.txt", b"%PDF-1.4\n", "application/pdf")
    with pytest.raises(BadRequestError) as exc_info:
        await read_and_validate_pdf(upload, max_size_bytes=1024)
    assert exc_info.value.code == ErrorCode.INVALID_FILE_TYPE


@pytest.mark.unit
async def test_read_and_validate_pdf_rejects_wrong_content_type() -> None:
    """Unsupported MIME content types fail with INVALID_FILE_TYPE."""
    upload = _make_upload_file("doc.pdf", b"%PDF-1.4\n", "text/plain")
    with pytest.raises(BadRequestError) as exc_info:
        await read_and_validate_pdf(upload, max_size_bytes=1024)
    assert exc_info.value.code == ErrorCode.INVALID_FILE_TYPE


@pytest.mark.unit
async def test_read_and_validate_pdf_rejects_empty_file() -> None:
    """Zero-byte PDFs fail with EMPTY_FILE."""
    upload = _make_upload_file("empty.pdf", b"", "application/pdf")
    with pytest.raises(BadRequestError) as exc_info:
        await read_and_validate_pdf(upload, max_size_bytes=1024)
    assert exc_info.value.code == ErrorCode.EMPTY_FILE


@pytest.mark.unit
async def test_read_and_validate_pdf_rejects_invalid_magic_bytes() -> None:
    """Files lacking %PDF- header fail with INVALID_PDF_HEADER."""
    upload = _make_upload_file("fake.pdf", b"NOT_A_PDF_DOCUMENT", "application/pdf")
    with pytest.raises(BadRequestError) as exc_info:
        await read_and_validate_pdf(upload, max_size_bytes=1024)
    assert exc_info.value.code == ErrorCode.INVALID_PDF_HEADER


@pytest.mark.unit
async def test_read_and_validate_pdf_rejects_oversized_file() -> None:
    """Files larger than max_size_bytes fail with 413 FILE_TOO_LARGE."""
    upload = _make_upload_file("big.pdf", b"%PDF-1.4\n" + b"a" * 100, "application/pdf")
    with pytest.raises(PayloadTooLargeError) as exc_info:
        await read_and_validate_pdf(upload, max_size_bytes=50)
    assert exc_info.value.status_code == 413
    assert exc_info.value.code == ErrorCode.FILE_TOO_LARGE
