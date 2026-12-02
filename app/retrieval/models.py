"""Shared domain models for hybrid retrieval."""

from dataclasses import dataclass
from uuid import UUID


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
