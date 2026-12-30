"""Structure-aware text chunking preserving document and page metadata."""

import re
from dataclasses import dataclass
from uuid import UUID

from app.ingestion.models import ParsedSection
from app.ingestion.pdf_parser import ParsedDocument
from app.nlp.segmentation import split_sentences

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_WORD_SPLIT_RE = re.compile(r"\s+")


@dataclass(frozen=True, slots=True)
class DocumentChunkData:
    """Chunk produced from a parsed document page, ready for embedding and persistence."""

    chunk_index: int
    page_number: int
    content: str
    token_count: int
    document_id: UUID | None = None
    section_title: str | None = None
    section_level: int | None = None


def estimate_token_count(text: str) -> int:
    """Estimate token count using whitespace-delimited words."""
    words = text.split()
    return max(1, len(words)) if text.strip() else 0


def _extract_overlap_tail(text: str, max_overlap: int) -> str:
    """Return up to max_overlap trailing characters snapped to a word boundary."""
    if max_overlap <= 0 or not text:
        return ""
    if len(text) <= max_overlap:
        return text.strip()

    tail = text[-max_overlap:]
    # Avoid starting an overlap prefix in the middle of a word when whitespace exists.
    first_space = tail.find(" ")
    if 0 < first_space < len(tail) - 1:
        snapped = tail[first_space + 1 :].strip()
        if snapped:
            return snapped
    return tail.strip()


def _pack_segments(segments: list[str], separator: str, max_size: int) -> list[str]:
    """Greedily combine segments with separator without exceeding max_size."""
    packed: list[str] = []
    current = ""

    for segment in segments:
        piece = segment.strip()
        if not piece:
            continue

        if not current:
            current = piece
            continue

        candidate = f"{current}{separator}{piece}"
        if len(candidate) <= max_size:
            current = candidate
        else:
            packed.append(current)
            current = piece

    if current:
        packed.append(current)
    return packed


class StructureAwareChunker:
    """Split normalized page text along structural boundaries with configurable overlap."""

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 150) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0:
            raise ValueError("chunk_overlap must be non-negative")
        if chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must be less than chunk_size")

        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_document(
        self,
        parsed_doc: ParsedDocument,
        *,
        document_id: UUID | None = None,
    ) -> list[DocumentChunkData]:
        """Chunk each page independently so every chunk maps to a single page_number."""
        chunks: list[DocumentChunkData] = []
        next_index = 0

        active_section: ParsedSection | None = None
        for page in parsed_doc.pages:
            page_sections = page.sections
            page_chunks = self._chunk_page_text(page.text)
            for content in page_chunks:
                matched = self._match_section(content, page_sections)
                if matched is not None:
                    active_section = matched
                chunks.append(
                    DocumentChunkData(
                        chunk_index=next_index,
                        page_number=page.page_number,
                        content=content,
                        token_count=estimate_token_count(content),
                        document_id=document_id,
                        section_title=active_section.title if active_section else None,
                        section_level=active_section.level if active_section else None,
                    )
                )
                next_index += 1

        return chunks

    @staticmethod
    def _match_section(
        content: str,
        page_sections: tuple[ParsedSection, ...],
    ) -> ParsedSection | None:
        """Return the last known section heading appearing in this chunk."""
        if not page_sections:
            return None
        lowered = content.lower()
        matched: ParsedSection | None = None
        for section in page_sections:
            if section.title.lower() in lowered:
                matched = section
        return matched

    def _chunk_page_text(self, text: str) -> list[str]:
        """Split a single page's text into structure-aware overlapping chunks."""
        cleaned = text.strip()
        if not cleaned:
            return []

        paragraphs = [p.strip() for p in _PARAGRAPH_SPLIT_RE.split(cleaned) if p.strip()]
        units: list[str] = []
        for paragraph in paragraphs:
            if len(paragraph) <= self.chunk_size:
                units.append(paragraph)
            else:
                units.extend(self._split_oversized_block(paragraph))

        base_chunks = _pack_segments(units, separator="\n\n", max_size=self.chunk_size)
        if self.chunk_overlap == 0 or len(base_chunks) <= 1:
            return base_chunks

        overlapped: list[str] = [base_chunks[0]]
        for chunk in base_chunks[1:]:
            prev = overlapped[-1]
            available_for_overlap = self.chunk_size - len(chunk) - 2
            if available_for_overlap <= 0:
                overlapped.append(chunk)
                continue

            overlap_budget = min(self.chunk_overlap, available_for_overlap)
            tail = _extract_overlap_tail(prev, overlap_budget)
            if tail and len(tail) + 2 + len(chunk) <= self.chunk_size:
                overlapped.append(f"{tail}\n\n{chunk}")
            else:
                overlapped.append(chunk)

        return overlapped

    def _split_oversized_block(self, block: str) -> list[str]:
        """Recursively split an oversized block along lines, sentences, words, or chars."""
        if len(block) <= self.chunk_size:
            return [block]

        levels: tuple[tuple[re.Pattern[str] | str, str], ...] = (
            (re.compile(r"\n"), "\n"),
            ("sentence", " "),
            (_WORD_SPLIT_RE, " "),
        )
        return self._split_recursive(block, levels=levels)

    def _split_recursive(
        self,
        text: str,
        *,
        levels: tuple[tuple[re.Pattern[str] | str, str], ...],
    ) -> list[str]:
        """Split text using progressively finer separators until all pieces fit chunk_size."""
        if len(text) <= self.chunk_size:
            return [text]

        if not levels:
            return [text[i : i + self.chunk_size] for i in range(0, len(text), self.chunk_size)]

        pattern, joiner = levels[0]
        if pattern == "sentence":
            parts = [part.strip() for part in split_sentences(text) if part.strip()]
        else:
            assert isinstance(pattern, re.Pattern)
            parts = [part.strip() for part in pattern.split(text) if part.strip()]

        # If separator did not divide the text, move directly to the next finer level.
        if len(parts) <= 1:
            return self._split_recursive(text, levels=levels[1:])

        normalized_parts: list[str] = []
        for part in parts:
            if len(part) <= self.chunk_size:
                normalized_parts.append(part)
            else:
                normalized_parts.extend(self._split_recursive(part, levels=levels[1:]))

        return _pack_segments(normalized_parts, separator=joiner, max_size=self.chunk_size)
