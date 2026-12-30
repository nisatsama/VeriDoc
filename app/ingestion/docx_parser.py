"""DOCX text, heading hierarchy, table, and core metadata extraction via python-docx."""

import re
from pathlib import Path
from zipfile import BadZipFile

from docx import Document as DocxDocument
from docx.oxml.ns import qn
from docx.table import Table
from docx.text.paragraph import Paragraph

from app.core.constants import DOCX_CONTENT_TYPE, ErrorCode
from app.core.exceptions import (
    BadRequestError,
    CorruptedDocumentError,
    DocumentParsingError,
    EmptyDocumentError,
)
from app.core.security import validate_docx_archive_safety
from app.ingestion.models import (
    DocumentMetadata,
    ParsedDocument,
    ParsedPage,
    ParsedSection,
    ParsedTable,
)
from app.ingestion.pdf_parser import normalize_extracted_text

_HEADING_STYLE_RE = re.compile(r"^(?:heading|title)\s*(\d)?$", re.IGNORECASE)


def _heading_level_from_style(style_name: str | None) -> int | None:
    """Map Word heading/title style names to hierarchy levels 1..6."""
    if not style_name:
        return None
    cleaned = style_name.strip()
    if cleaned.lower() == "title":
        return 1
    match = _HEADING_STYLE_RE.match(cleaned)
    if not match:
        return None
    digit = match.group(1)
    if digit is None:
        return 1
    level = int(digit)
    return max(1, min(level, 6))


def _iter_block_items(document: DocxDocument) -> list[Paragraph | Table]:
    """Return body paragraphs and tables in exact document reading order."""
    items: list[Paragraph | Table] = []
    body = document.element.body
    for child in body.iterchildren():
        if child.tag == qn("w:p"):
            items.append(Paragraph(child, document))
        elif child.tag == qn("w:tbl"):
            items.append(Table(child, document))
    return items


class DocxParser:
    """Extract normalized text, headings, tables, and core properties from DOCX files."""

    supported_extensions: tuple[str, ...] = (".docx",)
    supported_content_types: tuple[str, ...] = (DOCX_CONTENT_TYPE,)

    def __init__(
        self,
        *,
        max_uncompressed_bytes: int = 100 * 1024 * 1024,
        max_compression_ratio: int = 100,
        max_archive_entries: int = 1000,
    ) -> None:
        self._max_uncompressed_bytes = max_uncompressed_bytes
        self._max_compression_ratio = max_compression_ratio
        self._max_archive_entries = max_archive_entries

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a DOCX file into a structured ParsedDocument."""
        if not file_path.exists() or not file_path.is_file():
            raise DocumentParsingError(
                f"DOCX file '{file_path.name}' was not found.",
                code=ErrorCode.INVALID_DOCX,
            )

        try:
            validate_docx_archive_safety(
                file_path,
                max_uncompressed_bytes=self._max_uncompressed_bytes,
                max_compression_ratio=self._max_compression_ratio,
                max_entries=self._max_archive_entries,
            )
        except BadRequestError as exc:
            if exc.code == ErrorCode.INVALID_DOCX:
                raise CorruptedDocumentError(
                    f"DOCX file '{file_path.name}' is corrupted or unreadable."
                ) from exc
            raise DocumentParsingError(exc.message, code=exc.code) from exc

        try:
            doc = DocxDocument(str(file_path))
        except (BadZipFile, KeyError, ValueError, OSError, Exception) as exc:
            if isinstance(exc, DocumentParsingError):
                raise
            raise CorruptedDocumentError(
                f"DOCX file '{file_path.name}' is corrupted or unreadable."
            ) from exc

        blocks: list[str] = []
        sections: list[ParsedSection] = []
        tables: list[ParsedTable] = []

        for item in _iter_block_items(doc):
            if isinstance(item, Paragraph):
                text = normalize_extracted_text(item.text)
                if not text:
                    continue
                style_name = item.style.name if item.style is not None else None
                level = _heading_level_from_style(style_name)
                if level is not None:
                    sections.append(ParsedSection(title=text[:255], level=level, page_number=1))
                blocks.append(text)
            else:
                rows: list[tuple[str, ...]] = []
                for row in item.rows:
                    cells = tuple(normalize_extracted_text(cell.text) for cell in row.cells)
                    if any(cells):
                        rows.append(cells)
                if rows:
                    parsed_table = ParsedTable(page_number=1, rows=tuple(rows))
                    tables.append(parsed_table)
                    md_table = parsed_table.to_markdown()
                    if md_table:
                        blocks.append(md_table)

        full_text = "\n\n".join(blocks).strip()
        if not full_text:
            raise EmptyDocumentError(f"DOCX file '{file_path.name}' contains no extractable text.")

        props = doc.core_properties
        title = (props.title or "").strip() or (sections[0].title if sections else None)
        author = (props.author or "").strip() or None
        subject = (props.subject or "").strip() or None
        keywords_raw = tuple(k.strip() for k in (props.keywords or "").split(",") if k.strip())
        metadata = DocumentMetadata(
            source_format="docx",
            title=title[:255] if title else None,
            author=author[:255] if author else None,
            subject=subject[:255] if subject else None,
            keywords_raw=keywords_raw,
        )

        # DOCX stores logical flow rather than fixed PDF pages; map flow cleanly to page 1.
        page = ParsedPage(
            page_number=1,
            text=full_text,
            sections=tuple(sections),
            tables=tuple(tables),
        )
        return ParsedDocument(
            page_count=1,
            pages=(page,),
            source_format="docx",
            metadata=metadata,
            sections=tuple(sections),
            tables=tuple(tables),
        )
