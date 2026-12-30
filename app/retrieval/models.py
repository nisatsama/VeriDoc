"""Shared domain models, retrieval modes, and metadata filters for hybrid retrieval."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID


class RetrievalMode(StrEnum):
    """Selectable retrieval strategies for serving and ablation benchmarking."""

    LEXICAL = "lexical"
    VECTOR = "vector"
    HYBRID = "hybrid"
    HYBRID_RERANK = "hybrid_rerank"


@dataclass(frozen=True, slots=True)
class RetrievalFilters:
    """Optional metadata-aware narrowing constraints applied identically across retrievers."""

    categories: tuple[str, ...] = ()
    source_formats: tuple[str, ...] = ()
    languages: tuple[str, ...] = ()
    section_query: str | None = None

    @classmethod
    def from_sequences(
        cls,
        *,
        categories: Sequence[str] | None = None,
        source_formats: Sequence[str] | None = None,
        languages: Sequence[str] | None = None,
        section_query: str | None = None,
    ) -> "RetrievalFilters":
        """Normalize caller filter inputs cleanly (trimmed, deduplicated, lowercase codes)."""
        cleaned_section = section_query.strip() if section_query else None
        return cls(
            categories=tuple(
                dict.fromkeys(c.strip().lower() for c in (categories or ()) if c.strip())
            ),
            source_formats=tuple(
                dict.fromkeys(f.strip().lower() for f in (source_formats or ()) if f.strip())
            ),
            languages=tuple(
                dict.fromkeys(lang.strip().lower() for lang in (languages or ()) if lang.strip())
            ),
            section_query=cleaned_section or None,
        )

    @property
    def is_empty(self) -> bool:
        """Return True when no metadata constraints are configured."""
        return not (self.categories or self.source_formats or self.languages or self.section_query)


@dataclass(frozen=True, slots=True)
class RetrievalTimings:
    """Per-stage retrieval latency measurements in milliseconds."""

    lexical_ms: float = 0.0
    vector_ms: float = 0.0
    fusion_ms: float = 0.0
    rerank_ms: float = 0.0
    total_ms: float = 0.0


@dataclass(frozen=True, slots=True)
class LexicalSearchHit:
    """Ranked result returned by PostgreSQL lexical and exact-identifier retrieval."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    content: str
    page_number: int
    chunk_index: int
    token_count: int | None
    score: float
    rank: int
    matched_identifiers: tuple[str, ...] = ()
    section_title: str | None = None
    section_level: int | None = None


@dataclass(frozen=True, slots=True)
class VectorSearchHit:
    """Ranked result returned by pgvector cosine similarity search."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    content: str
    page_number: int
    chunk_index: int
    token_count: int | None
    similarity: float
    distance: float
    rank: int
    section_title: str | None = None
    section_level: int | None = None


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    """Final fused (and optionally reranked) chunk returned to downstream services."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    content: str
    page_number: int
    chunk_index: int
    token_count: int | None
    rrf_score: float
    lexical_score: float | None = None
    lexical_rank: int | None = None
    vector_score: float | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None
    matched_identifiers: tuple[str, ...] = ()
    section_title: str | None = None
    section_level: int | None = None
