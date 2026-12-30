"""PDF text, metadata, section heading, and table extraction using PyMuPDF."""

import logging
import re
from pathlib import Path
from typing import Any

import fitz

from app.core.constants import ALLOWED_PDF_CONTENT_TYPES, ALLOWED_PDF_EXTENSIONS, ErrorCode
from app.core.exceptions import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFParsingError,
)
from app.ingestion.models import (
    DocumentMetadata,
    ParsedDocument,
    ParsedPage,
    ParsedSection,
    ParsedTable,
)

logger = logging.getLogger(__name__)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ ]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

__all__ = [
    "ParsedDocument",
    "ParsedPage",
    "PyMuPDFParser",
    "normalize_extracted_text",
]


def normalize_extracted_text(raw_text: str) -> str:
    """Normalize extracted document text while preserving paragraph breaks."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\t", " ")
    text = _CONTROL_CHARS_RE.sub("", text)

    cleaned_lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(cleaned_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


def _extract_pdf_metadata(doc: fitz.Document) -> DocumentMetadata:
    """Extract safe title/author/subject/keywords from PDF document info dictionary."""
    raw_meta: dict[str, Any] = doc.metadata or {}

    def _clean(key: str) -> str | None:
        val = raw_meta.get(key)
        if not isinstance(val, str):
            return None
        cleaned = normalize_extracted_text(val)
        return cleaned[:255] if cleaned else None

    raw_keywords = raw_meta.get("keywords") or ""
    keywords_raw = (
        tuple(k.strip() for k in raw_keywords.split(",") if k.strip())
        if isinstance(raw_keywords, str)
        else ()
    )
    return DocumentMetadata(
        source_format="pdf",
        title=_clean("title"),
        author=_clean("author"),
        subject=_clean("subject"),
        keywords_raw=keywords_raw,
    )


def _extract_page_sections(page: fitz.Page, *, page_number: int) -> tuple[ParsedSection, ...]:
    """Infer heading candidates from font size relative to page body text and bold flags."""
    try:
        page_dict = page.get_text("dict")
    except (fitz.FileDataError, RuntimeError, ValueError, TypeError):
        return ()

    blocks = page_dict.get("blocks") if isinstance(page_dict, dict) else None
    if not isinstance(blocks, list):
        return ()

    line_records: list[tuple[str, float, bool]] = []
    font_sizes: list[float] = []

    for block in blocks:
        if not isinstance(block, dict) or block.get("type") != 0:
            continue
        for line in block.get("lines", ()):
            spans = line.get("spans", ())
            if not spans:
                continue
            text = normalize_extracted_text("".join(str(s.get("text", "")) for s in spans))
            if not text:
                continue
            sizes = [float(s.get("size", 0.0)) for s in spans if s.get("size")]
            if not sizes:
                continue
            max_size = max(sizes)
            is_bold = any(bool(int(s.get("flags", 0)) & 16) for s in spans)
            font_sizes.append(max_size)
            line_records.append((text, max_size, is_bold))

    if not font_sizes:
        return ()

    sorted_sizes = sorted(font_sizes)
    median_size = sorted_sizes[len(sorted_sizes) // 2]

    sections: list[ParsedSection] = []
    seen_titles: set[str] = set()
    for text, size, is_bold in line_records:
        if len(text) > 120 or len(text) < 2 or text.endswith("."):
            continue
        if size >= median_size * 1.35:
            level = 1
        elif size >= median_size * 1.15:
            level = 2
        elif is_bold and len(text.split()) <= 10:
            level = 3
        else:
            continue

        key = text.lower()
        if key not in seen_titles:
            seen_titles.add(key)
            sections.append(ParsedSection(title=text[:255], level=level, page_number=page_number))

    return tuple(sections)


def _extract_page_tables(page: fitz.Page, *, page_number: int) -> tuple[ParsedTable, ...]:
    """Extract tabular data using PyMuPDF find_tables() when available."""
    finder = getattr(page, "find_tables", None)
    if not callable(finder):
        return ()
    try:
        found = finder()
        raw_tables = getattr(found, "tables", ()) or ()
    except Exception:
        logger.debug("PDF table extraction skipped", extra={"page_number": page_number})
        return ()

    parsed: list[ParsedTable] = []
    for table in raw_tables:
        try:
            matrix = table.extract()
        except Exception:
            continue
        if not matrix:
            continue
        rows: list[tuple[str, ...]] = []
        for row in matrix:
            cleaned_row = tuple(
                normalize_extracted_text(cell) if isinstance(cell, str) else "" for cell in row
            )
            if any(cleaned_row):
                rows.append(cleaned_row)
        if len(rows) >= 2:
            parsed.append(ParsedTable(page_number=page_number, rows=tuple(rows)))
    return tuple(parsed)


class PyMuPDFParser:
    """Extract normalized page text, metadata, sections, and tables from PDF files."""

    supported_extensions: tuple[str, ...] = ALLOWED_PDF_EXTENSIONS
    supported_content_types: tuple[str, ...] = ALLOWED_PDF_CONTENT_TYPES

    def __init__(self, *, max_pages: int = 500) -> None:
        self._max_pages = max(1, int(max_pages))

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a PDF file into a ParsedDocument with 1-indexed page numbers."""
        if not file_path.exists() or not file_path.is_file():
            raise PDFParsingError(
                f"PDF file '{file_path.name}' was not found.",
                code=ErrorCode.PDF_FILE_NOT_FOUND,
            )

        try:
            doc = fitz.open(file_path)
        except (fitz.FileDataError, RuntimeError, ValueError, OSError) as exc:
            raise CorruptedPDFError(
                f"PDF file '{file_path.name}' is corrupted or unreadable."
            ) from exc

        try:
            if doc.needs_pass or (doc.is_encrypted and doc.authenticate("") == 0):
                raise EncryptedPDFError(
                    f"PDF file '{file_path.name}' is encrypted and requires a password."
                )

            page_count = doc.page_count
            if page_count <= 0:
                raise EmptyPDFError(f"PDF file '{file_path.name}' contains zero pages.")
            if page_count > self._max_pages:
                raise PDFParsingError(
                    f"PDF file '{file_path.name}' exceeds maximum allowed pages "
                    f"({page_count} > {self._max_pages}).",
                    code=ErrorCode.UNSAFE_FILE,
                )

            metadata = _extract_pdf_metadata(doc)
            pages: list[ParsedPage] = []
            all_sections: list[ParsedSection] = []
            all_tables: list[ParsedTable] = []

            for idx in range(page_count):
                page_number = idx + 1
                try:
                    page_obj = doc.load_page(idx)
                    raw_text = page_obj.get_text("text")
                except (fitz.FileDataError, RuntimeError, ValueError) as exc:
                    raise CorruptedPDFError(
                        f"Failed to read page {page_number} of '{file_path.name}'."
                    ) from exc

                normalized = normalize_extracted_text(raw_text)
                if normalized:
                    page_sections = _extract_page_sections(page_obj, page_number=page_number)
                    page_tables = _extract_page_tables(page_obj, page_number=page_number)
                    all_sections.extend(page_sections)
                    all_tables.extend(page_tables)
                    pages.append(
                        ParsedPage(
                            page_number=page_number,
                            text=normalized,
                            sections=page_sections,
                            tables=page_tables,
                        )
                    )

            if not pages:
                raise EmptyPDFError(f"PDF file '{file_path.name}' contains no extractable text.")

            if metadata.title is None and all_sections:
                metadata = DocumentMetadata(
                    source_format="pdf",
                    title=all_sections[0].title,
                    author=metadata.author,
                    subject=metadata.subject,
                    keywords_raw=metadata.keywords_raw,
                    extra=metadata.extra,
                )

            return ParsedDocument(
                page_count=page_count,
                pages=tuple(pages),
                source_format="pdf",
                metadata=metadata,
                sections=tuple(all_sections),
                tables=tuple(all_tables),
            )
        finally:
            doc.close()
