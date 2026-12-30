"""Reciprocal Rank Fusion (RRF) for merging lexical and semantic rankings."""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from app.retrieval.models import LexicalSearchHit, RetrievedChunk, VectorSearchHit


@dataclass
class _FusionAccumulator:
    """Mutable intermediate accumulator keyed by chunk_id."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    content: str
    page_number: int
    chunk_index: int
    token_count: int | None
    rrf_score: float = 0.0
    lexical_score: float | None = None
    lexical_rank: int | None = None
    vector_score: float | None = None
    vector_rank: int | None = None
    matched_identifiers: tuple[str, ...] = ()
    section_title: str | None = None
    section_level: int | None = None


def reciprocal_rank_fusion(
    lexical_hits: Sequence[LexicalSearchHit],
    vector_hits: Sequence[VectorSearchHit],
    *,
    rrf_k: int = 60,
    top_k: int | None = None,
) -> list[RetrievedChunk]:
    """Merge and deduplicate lexical and semantic hits via Reciprocal Rank Fusion."""
    if rrf_k <= 0:
        raise ValueError("rrf_k must be positive")
    if top_k is not None and top_k <= 0:
        raise ValueError("top_k must be positive")

    accumulators: dict[UUID, _FusionAccumulator] = {}

    # Preserve best rank if a caller accidentally supplies duplicate chunk entries.
    seen_lexical: set[UUID] = set()
    for hit in lexical_hits:
        if hit.chunk_id in seen_lexical:
            continue
        seen_lexical.add(hit.chunk_id)

        acc = accumulators.get(hit.chunk_id)
        if acc is None:
            acc = _FusionAccumulator(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                filename=hit.filename,
                content=hit.content,
                page_number=hit.page_number,
                chunk_index=hit.chunk_index,
                token_count=hit.token_count,
                section_title=hit.section_title,
                section_level=hit.section_level,
            )
            accumulators[hit.chunk_id] = acc

        acc.rrf_score += 1.0 / (rrf_k + hit.rank)
        acc.lexical_score = hit.score
        acc.lexical_rank = hit.rank
        acc.matched_identifiers = hit.matched_identifiers
        if acc.section_title is None and hit.section_title is not None:
            acc.section_title = hit.section_title
            acc.section_level = hit.section_level

    seen_vector: set[UUID] = set()
    for hit in vector_hits:
        if hit.chunk_id in seen_vector:
            continue
        seen_vector.add(hit.chunk_id)

        acc = accumulators.get(hit.chunk_id)
        if acc is None:
            acc = _FusionAccumulator(
                chunk_id=hit.chunk_id,
                document_id=hit.document_id,
                filename=hit.filename,
                content=hit.content,
                page_number=hit.page_number,
                chunk_index=hit.chunk_index,
                token_count=hit.token_count,
                section_title=hit.section_title,
                section_level=hit.section_level,
            )
            accumulators[hit.chunk_id] = acc

        acc.rrf_score += 1.0 / (rrf_k + hit.rank)
        acc.vector_score = hit.similarity
        acc.vector_rank = hit.rank
        if acc.section_title is None and hit.section_title is not None:
            acc.section_title = hit.section_title
            acc.section_level = hit.section_level

    def _sort_key(item: _FusionAccumulator) -> tuple[float, int, float, float, str, int]:
        ranks = [r for r in (item.lexical_rank, item.vector_rank) if r is not None]
        best_rank = min(ranks) if ranks else rrf_k + 1
        return (
            -item.rrf_score,
            best_rank,
            -(item.vector_score if item.vector_score is not None else -1.0),
            -(item.lexical_score if item.lexical_score is not None else -1.0),
            str(item.document_id),
            item.chunk_index,
        )

    ordered = sorted(accumulators.values(), key=_sort_key)
    if top_k is not None:
        ordered = ordered[:top_k]

    return [
        RetrievedChunk(
            chunk_id=item.chunk_id,
            document_id=item.document_id,
            filename=item.filename,
            content=item.content,
            page_number=item.page_number,
            chunk_index=item.chunk_index,
            token_count=item.token_count,
            rrf_score=item.rrf_score,
            lexical_score=item.lexical_score,
            lexical_rank=item.lexical_rank,
            vector_score=item.vector_score,
            vector_rank=item.vector_rank,
            matched_identifiers=item.matched_identifiers,
            section_title=item.section_title,
            section_level=item.section_level,
        )
        for item in ordered
    ]
