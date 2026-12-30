"""Unit tests for DOCX/TXT parsers, ParserRegistry, and structured PDF extraction."""

from pathlib import Path

import fitz
import pytest
from app.core.constants import DOCX_CONTENT_TYPE, ErrorCode
from app.core.exceptions import (
    BadRequestError,
    CorruptedDocumentError,
    DocumentParsingError,
    EmptyDocumentError,
)
from app.ingestion.docx_parser import DocxParser
from app.ingestion.pdf_parser import PyMuPDFParser
from app.ingestion.registry import build_default_parser_registry
from app.ingestion.txt_parser import TxtParser
from docx import Document as DocxDocument


def _write_sample_docx(path: Path, *, empty: bool = False) -> Path:
    doc = DocxDocument()
    if not empty:
        doc.core_properties.title = "Security Architecture Guide"
        doc.core_properties.author = "Alice Engineer"
        doc.core_properties.keywords = "security, architecture"
        doc.add_heading("Introduction", level=1)
        doc.add_paragraph("VeriDoc enforces strict citation provenance across uploaded files.")
        doc.add_heading("Encryption Standards", level=2)
        doc.add_paragraph("Data at rest uses AES-256 encryption with rotated keys.")
        table = doc.add_table(rows=2, cols=2)
        table.cell(0, 0).text = "Control"
        table.cell(0, 1).text = "Standard"
        table.cell(1, 0).text = "TLS"
        table.cell(1, 1).text = "1.3"
    doc.save(str(path))
    return path


@pytest.mark.unit
def test_docx_parser_extracts_headings_tables_and_metadata(tmp_path: Path) -> None:
    docx_path = _write_sample_docx(tmp_path / "guide.docx")
    parsed = DocxParser().parse(docx_path)

    assert parsed.source_format == "docx"
    assert parsed.page_count == 1
    assert parsed.metadata.title == "Security Architecture Guide"
    assert parsed.metadata.author == "Alice Engineer"
    assert parsed.metadata.keywords_raw == ("security", "architecture")
    assert [(s.title, s.level) for s in parsed.sections] == [
        ("Introduction", 1),
        ("Encryption Standards", 2),
    ]
    assert len(parsed.tables) == 1
    assert "| Control | Standard |" in parsed.full_text
    assert "| TLS | 1.3 |" in parsed.full_text


@pytest.mark.unit
def test_docx_parser_handles_empty_corrupted_and_missing(tmp_path: Path) -> None:
    empty_path = _write_sample_docx(tmp_path / "empty.docx", empty=True)
    with pytest.raises(EmptyDocumentError):
        DocxParser().parse(empty_path)

    corrupt_path = tmp_path / "corrupt.docx"
    corrupt_path.write_bytes(b"not a valid zip docx payload")
    with pytest.raises(CorruptedDocumentError):
        DocxParser().parse(corrupt_path)

    with pytest.raises(DocumentParsingError) as missing_exc:
        DocxParser().parse(tmp_path / "missing.docx")
    assert missing_exc.value.code == ErrorCode.INVALID_DOCX


@pytest.mark.unit
def test_txt_parser_extracts_headings_encodings_and_rejects_binary(tmp_path: Path) -> None:
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text(
        "# Release Overview\n\nVeriDoc supports multi-format uploads.\n\n"
        "Performance\n-----------\n\nLatency stays under 200ms.\n",
        encoding="utf-8-sig",
    )
    parsed = TxtParser().parse(txt_path)

    assert parsed.source_format == "txt"
    assert parsed.metadata.title == "Release Overview"
    assert parsed.metadata.extra["encoding"] == "utf-8-sig"
    assert [(s.title, s.level) for s in parsed.sections] == [
        ("Release Overview", 1),
        ("Performance", 2),
    ]

    empty_txt = tmp_path / "empty.txt"
    empty_txt.write_text("   \n\t\n", encoding="utf-8")
    with pytest.raises(EmptyDocumentError):
        TxtParser().parse(empty_txt)

    binary_txt = tmp_path / "binary.txt"
    binary_txt.write_bytes(b"hello\x00world")
    with pytest.raises(CorruptedDocumentError):
        TxtParser().parse(binary_txt)

    with pytest.raises(DocumentParsingError) as missing_exc:
        TxtParser().parse(tmp_path / "missing.txt")
    assert missing_exc.value.code == ErrorCode.INVALID_TXT


@pytest.mark.unit
def test_parser_registry_dispatches_and_rejects_unsupported(tmp_path: Path) -> None:
    registry = build_default_parser_registry()
    assert registry.supported_extensions == (".pdf", ".docx", ".txt")
    assert DOCX_CONTENT_TYPE in registry.supported_content_types

    txt_path = tmp_path / "sample.txt"
    txt_path.write_text("Hello world from plain text document.", encoding="utf-8")
    parsed = registry.parse(txt_path)
    assert parsed.source_format == "txt"

    csv_path = tmp_path / "data.csv"
    csv_path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(BadRequestError) as exc_info:
        registry.parse(csv_path)
    assert exc_info.value.code == ErrorCode.INVALID_FILE_TYPE


@pytest.mark.unit
def test_pdf_parser_extracts_metadata_and_heading_sections(tmp_path: Path) -> None:
    pdf_path = tmp_path / "structured.pdf"
    doc = fitz.open()
    try:
        doc.set_metadata({"title": "Annual Engineering Report", "author": "Bob Lead"})
        page = doc.new_page()
        page.insert_text((72, 80), "Executive Summary", fontsize=20)
        page.insert_text(
            (72, 120),
            "This report reviews system reliability, latency, and database indexing.",
            fontsize=11,
        )
        page.insert_text(
            (72, 150),
            "PostgreSQL pgvector queries met target throughput across all workloads.",
            fontsize=11,
        )
        doc.save(str(pdf_path))
    finally:
        doc.close()

    parsed = PyMuPDFParser().parse(pdf_path)
    assert parsed.source_format == "pdf"
    assert parsed.metadata.title == "Annual Engineering Report"
    assert parsed.metadata.author == "Bob Lead"
    assert any(s.title == "Executive Summary" and s.level == 1 for s in parsed.sections)
