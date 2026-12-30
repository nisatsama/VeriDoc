"""Unit tests for PDF upload validation, filename sanitization, and storage path guards."""

import hashlib
import io
from pathlib import Path

import pytest
from app.core.constants import DOCX_CONTENT_TYPE, ErrorCode
from app.core.exceptions import BadRequestError, PayloadTooLargeError
from app.services.document_service import (
    read_and_validate_pdf,
    resolve_safe_storage_path,
    sanitize_filename,
    stream_and_validate_document_to_file,
    stream_and_validate_pdf_to_file,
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


@pytest.mark.unit
async def test_stream_and_validate_pdf_to_file_streams_and_cleans_up_failures(
    tmp_path: Path,
) -> None:
    """Streaming upload validates incrementally, computes SHA-256, and deletes bad temp files."""
    payload = b"%PDF-1.7\n" + (b"x" * (128 * 1024)) + b"\n%%EOF"
    target = tmp_path / "valid.pdf"
    filename, size, checksum, content_type = await stream_and_validate_pdf_to_file(
        _make_upload_file("../streamed.pdf", payload, "application/pdf"),
        target_path=target,
        max_size_bytes=256 * 1024,
    )
    assert filename == "streamed.pdf"
    assert size == len(payload)
    assert checksum == hashlib.sha256(payload).hexdigest()
    assert content_type == "application/pdf"
    assert target.read_bytes() == payload

    # Magic bytes split across tiny reads still validate cleanly.
    class _SplitHeaderUpload(UploadFile):
        def __init__(self, parts: list[bytes]) -> None:
            super().__init__(
                file=io.BytesIO(),
                filename="split.pdf",
                headers=Headers({"content-type": "application/pdf"}),
            )
            self._parts = parts

        async def read(self, size: int = -1) -> bytes:  # noqa: ARG002
            return self._parts.pop(0) if self._parts else b""

    split_target = tmp_path / "split.pdf"
    _, split_size, _, _ = await stream_and_validate_pdf_to_file(
        _SplitHeaderUpload([b"%PD", b"F-1.4\n", b"body"]),
        target_path=split_target,
        max_size_bytes=1024,
    )
    assert split_size == len(b"%PDF-1.4\nbody")
    assert split_target.exists()

    # Empty, short, bad-header, and oversized streams all remove their temp file.
    for name, bad_data, limit, expected_code in (
        ("empty.pdf", b"", 1024, ErrorCode.EMPTY_FILE),
        ("short.pdf", b"%PD", 1024, ErrorCode.INVALID_PDF_HEADER),
        ("bad.pdf", b"HELLO WORLD", 1024, ErrorCode.INVALID_PDF_HEADER),
        ("big.pdf", b"%PDF-1.4\n" + b"a" * 100, 32, ErrorCode.FILE_TOO_LARGE),
    ):
        bad_target = tmp_path / name
        with pytest.raises((BadRequestError, PayloadTooLargeError)) as exc_info:
            await stream_and_validate_pdf_to_file(
                _make_upload_file(name, bad_data, "application/pdf"),
                target_path=bad_target,
                max_size_bytes=limit,
            )
        assert exc_info.value.code == expected_code
        assert not bad_target.exists()


@pytest.mark.unit
async def test_stream_and_validate_document_supports_docx_and_txt(tmp_path: Path) -> None:
    """Multi-format streaming accepts valid DOCX/TXT and rejects binary/bad-header/unsupported."""
    docx_target = tmp_path / "doc.docx"
    docx_bytes = b"PK\x03\x04fake-docx-zip-content"
    name, size, _sha, mime, fmt = await stream_and_validate_document_to_file(
        _make_upload_file("report.docx", docx_bytes, DOCX_CONTENT_TYPE),
        target_path=docx_target,
        max_size_bytes=1024,
    )
    assert (name, size, mime, fmt) == ("report.docx", len(docx_bytes), DOCX_CONTENT_TYPE, "docx")
    assert docx_target.exists()

    txt_target = tmp_path / "notes.txt"
    txt_bytes = b"Plain text document content."
    name, size, _sha, mime, fmt = await stream_and_validate_document_to_file(
        _make_upload_file("notes.txt", txt_bytes, "text/plain"),
        target_path=txt_target,
        max_size_bytes=1024,
    )
    assert (name, size, mime, fmt) == ("notes.txt", len(txt_bytes), "text/plain", "txt")
    assert txt_target.exists()

    bad_docx = tmp_path / "bad.docx"
    with pytest.raises(BadRequestError) as docx_exc:
        await stream_and_validate_document_to_file(
            _make_upload_file("bad.docx", b"NOT_A_ZIP_ARCHIVE", DOCX_CONTENT_TYPE),
            target_path=bad_docx,
            max_size_bytes=1024,
        )
    assert docx_exc.value.code == ErrorCode.INVALID_DOCX
    assert not bad_docx.exists()

    bin_txt = tmp_path / "bin.txt"
    with pytest.raises(BadRequestError) as txt_exc:
        await stream_and_validate_document_to_file(
            _make_upload_file("bin.txt", b"abc\x00def", "text/plain"),
            target_path=bin_txt,
            max_size_bytes=1024,
        )
    assert txt_exc.value.code == ErrorCode.INVALID_TXT
    assert not bin_txt.exists()

    csv_target = tmp_path / "bad.csv"
    with pytest.raises(BadRequestError) as csv_exc:
        await stream_and_validate_document_to_file(
            _make_upload_file("bad.csv", b"a,b\n1,2\n", "text/csv"),
            target_path=csv_target,
            max_size_bytes=1024,
        )
    assert csv_exc.value.code == ErrorCode.INVALID_FILE_TYPE
    assert not csv_target.exists()
