"""Parser registry dispatching multi-format uploads to format-specific parsers."""

from collections.abc import Sequence
from pathlib import Path

from app.core.constants import ErrorCode
from app.core.exceptions import BadRequestError
from app.ingestion.base import DocumentParserProtocol
from app.ingestion.docx_parser import DocxParser
from app.ingestion.models import ParsedDocument
from app.ingestion.pdf_parser import PyMuPDFParser
from app.ingestion.txt_parser import TxtParser


class ParserRegistry:
    """Maps file extensions to registered DocumentParserProtocol implementations."""

    def __init__(self, parsers: Sequence[DocumentParserProtocol]) -> None:
        self._by_extension: dict[str, DocumentParserProtocol] = {}
        self._parsers: list[DocumentParserProtocol] = []
        for parser in parsers:
            self.register(parser)

    def register(self, parser: DocumentParserProtocol) -> None:
        """Register a parser for each of its declared lowercase extensions."""
        self._parsers.append(parser)
        for ext in parser.supported_extensions:
            normalized = ext.lower()
            if not normalized.startswith("."):
                normalized = f".{normalized}"
            self._by_extension[normalized] = parser

    @property
    def supported_extensions(self) -> tuple[str, ...]:
        """All registered lowercase file extensions."""
        return tuple(self._by_extension.keys())

    @property
    def supported_content_types(self) -> tuple[str, ...]:
        """All registered lowercase MIME content types."""
        seen: list[str] = []
        for parser in self._parsers:
            for mime in parser.supported_content_types:
                if mime not in seen:
                    seen.append(mime)
        return tuple(seen)

    def get_parser(self, file_path: Path) -> DocumentParserProtocol:
        """Return the parser registered for file_path's extension or raise BadRequestError."""
        ext = file_path.suffix.lower()
        parser = self._by_extension.get(ext)
        if parser is None:
            allowed = ", ".join(self.supported_extensions)
            raise BadRequestError(
                f"Unsupported file extension '{ext or '(none)'}'. Supported: {allowed}.",
                code=ErrorCode.INVALID_FILE_TYPE,
            )
        return parser

    def parse(self, file_path: Path) -> ParsedDocument:
        """Dispatch file_path to its registered parser."""
        return self.get_parser(file_path).parse(file_path)


def build_default_parser_registry(
    *,
    max_pdf_pages: int = 500,
    docx_max_uncompressed_bytes: int = 100 * 1024 * 1024,
    docx_max_compression_ratio: int = 100,
    docx_max_archive_entries: int = 1000,
) -> ParserRegistry:
    """Construct the default VeriDoc registry supporting PDF, DOCX, and TXT."""
    return ParserRegistry(
        parsers=(
            PyMuPDFParser(max_pages=max_pdf_pages),
            DocxParser(
                max_uncompressed_bytes=docx_max_uncompressed_bytes,
                max_compression_ratio=docx_max_compression_ratio,
                max_archive_entries=docx_max_archive_entries,
            ),
            TxtParser(),
        )
    )
