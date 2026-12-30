"""Shared structured document models produced by all format parsers."""

from dataclasses import dataclass, field


@dataclass(frozen=True, slots=True)
class ParsedSection:
    """Heading/subheading metadata preserving document section hierarchy."""

    title: str
    level: int
    page_number: int = 1


@dataclass(frozen=True, slots=True)
class ParsedTable:
    """Extracted tabular block represented as header/rows with source provenance."""

    page_number: int
    rows: tuple[tuple[str, ...], ...]

    def to_markdown(self) -> str:
        """Render extracted table rows as a compact pipe-delimited markdown table."""
        if not self.rows:
            return ""
        header = self.rows[0]
        lines = [
            "| " + " | ".join(cell.replace("|", "\\|") for cell in header) + " |",
            "| " + " | ".join("---" for _ in header) + " |",
        ]
        for row in self.rows[1:]:
            padded = row + ("",) * max(0, len(header) - len(row))
            lines.append("| " + " | ".join(cell.replace("|", "\\|") for cell in padded) + " |")
        return "\n".join(lines)


@dataclass(frozen=True, slots=True)
class DocumentMetadata:
    """Format-independent source metadata extracted before NLP enrichment."""

    source_format: str = "pdf"
    title: str | None = None
    author: str | None = None
    subject: str | None = None
    keywords_raw: tuple[str, ...] = ()
    extra: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class ParsedPage:
    """Normalized text extracted from a single logical page (1-indexed)."""

    page_number: int
    text: str
    sections: tuple[ParsedSection, ...] = ()
    tables: tuple[ParsedTable, ...] = ()


@dataclass(frozen=True, slots=True)
class ParsedDocument:
    """Extracted document representation preserving pages, structure, and metadata."""

    page_count: int
    pages: tuple[ParsedPage, ...]
    source_format: str = "pdf"
    metadata: DocumentMetadata = field(default_factory=DocumentMetadata)
    sections: tuple[ParsedSection, ...] = ()
    tables: tuple[ParsedTable, ...] = ()

    @property
    def full_text(self) -> str:
        """Return concatenated page text separated by blank lines."""
        return "\n\n".join(page.text for page in self.pages if page.text)
