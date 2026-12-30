"""Plain-text (TXT/Markdown) extraction with encoding safety and heading detection."""

import re
from pathlib import Path

from app.core.constants import ErrorCode
from app.core.exceptions import (
    CorruptedDocumentError,
    DocumentParsingError,
    EmptyDocumentError,
)
from app.ingestion.models import (
    DocumentMetadata,
    ParsedDocument,
    ParsedPage,
    ParsedSection,
)
from app.ingestion.pdf_parser import normalize_extracted_text

_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_SETEX_UNDERLINE_RE = re.compile(r"^([=-]{3,})\s*$")


def _decode_text_bytes(raw_bytes: bytes, *, filename: str) -> tuple[str, str]:
    """Reject binary payloads and decode plain text safely (UTF-8 / UTF-8-SIG / latin-1)."""
    if b"\x00" in raw_bytes:
        raise CorruptedDocumentError(
            f"Text file '{filename}' appears to contain binary data and cannot be parsed."
        )

    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding), encoding
        except UnicodeDecodeError:
            continue

    raise CorruptedDocumentError(
        f"Text file '{filename}' could not be decoded as supported text encoding."
    )


def _detect_txt_sections(text: str) -> list[ParsedSection]:
    """Detect ATX (# heading) and Setext (=== / ---) headings from normalized text."""
    lines = text.split("\n")
    sections: list[ParsedSection] = []

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue

        atx = _ATX_HEADING_RE.match(stripped)
        if atx:
            level = len(atx.group(1))
            title = atx.group(2).strip()[:255]
            if title:
                sections.append(ParsedSection(title=title, level=level, page_number=1))
            continue

        if idx + 1 < len(lines):
            next_line = lines[idx + 1].strip()
            setex = _SETEX_UNDERLINE_RE.match(next_line)
            if setex and len(stripped) <= 200 and not stripped.startswith(("-", "=")):
                level = 1 if setex.group(1).startswith("=") else 2
                sections.append(ParsedSection(title=stripped[:255], level=level, page_number=1))

    return sections


class TxtParser:
    """Extract normalized text, headings, and basic metadata from UTF-8/plain TXT files."""

    supported_extensions: tuple[str, ...] = (".txt",)
    supported_content_types: tuple[str, ...] = ("text/plain",)

    def parse(self, file_path: Path) -> ParsedDocument:
        """Parse a TXT file into a structured ParsedDocument."""
        if not file_path.exists() or not file_path.is_file():
            raise DocumentParsingError(
                f"Text file '{file_path.name}' was not found.",
                code=ErrorCode.INVALID_TXT,
            )

        try:
            raw_bytes = file_path.read_bytes()
        except OSError as exc:
            raise CorruptedDocumentError(
                f"Text file '{file_path.name}' could not be read."
            ) from exc

        decoded, used_encoding = _decode_text_bytes(raw_bytes, filename=file_path.name)
        normalized = normalize_extracted_text(decoded)
        if not normalized:
            raise EmptyDocumentError(f"Text file '{file_path.name}' contains no extractable text.")

        sections = _detect_txt_sections(normalized)
        first_line = next((line.strip() for line in normalized.split("\n") if line.strip()), None)
        title = sections[0].title if sections else (first_line[:120] if first_line else None)

        metadata = DocumentMetadata(
            source_format="txt",
            title=title[:255] if title else None,
            extra={"encoding": used_encoding},
        )
        page = ParsedPage(
            page_number=1,
            text=normalized,
            sections=tuple(sections),
        )
        return ParsedDocument(
            page_count=1,
            pages=(page,),
            source_format="txt",
            metadata=metadata,
            sections=tuple(sections),
        )
