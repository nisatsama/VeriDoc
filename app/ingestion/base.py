"""Parser interface protocol for multi-format document extraction."""

from pathlib import Path
from typing import Protocol, runtime_checkable

from app.ingestion.models import ParsedDocument


@runtime_checkable
class DocumentParserProtocol(Protocol):
    """Abstract interface implemented by PDF, DOCX, and TXT document parsers."""

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """Lowercase file extensions handled by this parser (e.g. ('.pdf',))."""

    @property
    def supported_content_types(self) -> tuple[str, ...]:
        """Lowercase MIME types handled by this parser."""

    def parse(self, file_path: Path) -> ParsedDocument:
        """Extract normalized text, structure, and source metadata from file_path."""
