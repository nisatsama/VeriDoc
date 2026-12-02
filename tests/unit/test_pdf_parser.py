"""Unit tests for PyMuPDF PDF text extraction, normalization, and error handling."""

from pathlib import Path

import fitz
import pytest
from app.core.constants import ErrorCode
from app.core.exceptions import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFParsingError,
)
from app.ingestion.pdf_parser import PyMuPDFParser, normalize_extracted_text


def _create_pdf(path: Path, pages_text: list[str], *, password: str | None = None) -> Path:
    """Create a real PDF file on disk using PyMuPDF for testing."""
    doc = fitz.open()
    for text in pages_text:
        page = doc.new_page()
        if text:
            page.insert_text((72, 72), text)

    if password is not None:
        doc.save(
            path,
            encryption=fitz.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password,
        )
    else:
        doc.save(path)
    doc.close()
    return path


@pytest.mark.unit
def test_normalize_extracted_text_preserves_paragraphs_and_cleans_noise() -> None:
    """Normalization cleans control chars/extra spaces while keeping paragraph breaks."""
    raw = "Policy\u00a0ID:\tHR-2026-014  \r\n\r\n\r\n  Employees\x00   receive  paid   leave.\r\n"
    normalized = normalize_extracted_text(raw)
    assert normalized == "Policy ID: HR-2026-014\n\nEmployees receive paid leave."


@pytest.mark.unit
def test_parser_extracts_multipage_text_preserving_page_numbers(tmp_path: Path) -> None:
    """PyMuPDFParser extracts normalized text per page with 1-indexed page numbers."""
    pdf_path = _create_pdf(
        tmp_path / "handbook.pdf",
        [
            "Page one policy overview.",
            "",
            "Page three section 4.2.1 details.",
        ],
    )

    parsed = PyMuPDFParser().parse(pdf_path)

    assert parsed.page_count == 3
    assert len(parsed.pages) == 2
    assert parsed.pages[0].page_number == 1
    assert "Page one policy overview." in parsed.pages[0].text
    assert parsed.pages[1].page_number == 3
    assert "Page three section 4.2.1 details." in parsed.pages[1].text


@pytest.mark.unit
def test_parser_raises_for_missing_file(tmp_path: Path) -> None:
    """Missing PDF files raise PDFParsingError with PDF_FILE_NOT_FOUND."""
    with pytest.raises(PDFParsingError) as exc_info:
        PyMuPDFParser().parse(tmp_path / "does_not_exist.pdf")
    assert exc_info.value.code == ErrorCode.PDF_FILE_NOT_FOUND


@pytest.mark.unit
def test_parser_raises_for_corrupted_pdf(tmp_path: Path) -> None:
    """Malformed PDF bytes raise CorruptedPDFError."""
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"%PDF-1.4\nnot valid pdf objects %%corrupted")

    with pytest.raises(CorruptedPDFError) as exc_info:
        PyMuPDFParser().parse(bad_pdf)
    assert exc_info.value.code == ErrorCode.PDF_CORRUPTED


@pytest.mark.unit
def test_parser_raises_for_encrypted_pdf(tmp_path: Path) -> None:
    """Password-protected PDFs raise EncryptedPDFError."""
    enc_pdf = _create_pdf(
        tmp_path / "locked.pdf",
        ["Confidential content"],
        password="secret-password",
    )

    with pytest.raises(EncryptedPDFError) as exc_info:
        PyMuPDFParser().parse(enc_pdf)
    assert exc_info.value.code == ErrorCode.PDF_ENCRYPTED


@pytest.mark.unit
def test_parser_raises_for_empty_text_pdf(tmp_path: Path) -> None:
    """PDFs with pages containing no extractable text raise EmptyPDFError."""
    empty_pdf = _create_pdf(tmp_path / "blank.pdf", ["", "   "])

    with pytest.raises(EmptyPDFError) as exc_info:
        PyMuPDFParser().parse(empty_pdf)
    assert exc_info.value.code == ErrorCode.PDF_EMPTY
