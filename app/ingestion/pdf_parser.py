"""PDF text extraction and normalization using PyMuPDF."""

import re
from dataclasses import dataclass
from pathlib import Path

import fitz

from app.core.constants import ErrorCode
from app.core.exceptions import (
    CorruptedPDFError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFParsingError,
)

_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_MULTI_SPACE_RE = re.compile(r"[ ]{2,}")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """Normalized text extracted from a single PDF page (1-indexed)."""

    page_number: int
    text: str


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Extracted document representation preserving total page count and page texts."""

    page_count: int
    pages: tuple[ParsedPage, ...]


def normalize_extracted_text(raw_text: str) -> str:
    """Normalize PDF-extracted text while preserving paragraph breaks."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
    text = text.replace("\t", " ")
    text = _CONTROL_CHARS_RE.sub("", text)

    cleaned_lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    joined = "\n".join(cleaned_lines)
    joined = _MULTI_NEWLINE_RE.sub("\n\n", joined)
    return joined.strip()


class PyMuPDFParser:
    """Extract and normalize page-level text from PDF files via PyMuPDF."""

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

            pages: list[ParsedPage] = []
            for idx in range(page_count):
                try:
                    raw_text = doc.load_page(idx).get_text("text")
                except (fitz.FileDataError, RuntimeError, ValueError) as exc:
                    raise CorruptedPDFError(
                        f"Failed to read page {idx + 1} of '{file_path.name}'."
                    ) from exc

                normalized = normalize_extracted_text(raw_text)
                if normalized:
                    pages.append(ParsedPage(page_number=idx + 1, text=normalized))

            if not pages:
                raise EmptyPDFError(f"PDF file '{file_path.name}' contains no extractable text.")

            return ParsedDocument(page_count=page_count, pages=tuple(pages))
        finally:
            doc.close()
