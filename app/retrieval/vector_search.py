"""Semantic retrieval using EmbeddingProvider and pgvector cosine similarity."""

from collections.abc import Sequence
from uuid import UUID

from app.ingestion.embeddings import EmbeddingProvider
from app.repositories.chunk_repository import ChunkRepository
from app.retrieval.models import RetrievalFilters, VectorSearchHit


class PgVectorSearcher:
    """Embeds natural-language queries and queries pgvector cosine distance."""

    def __init__(
        self,
        *,
        chunk_repository: ChunkRepository,
        embedder: EmbeddingProvider,
    ) -> None:
        self._chunk_repository = chunk_repository
        self._embedder = embedder

    async def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        document_ids: Sequence[UUID] | None = None,
        only_completed_documents: bool = True,
        filters: RetrievalFilters | None = None,
    ) -> list[VectorSearchHit]:
        """Embed query and return ranked semantic hits from pgvector."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        cleaned = query.strip()
        if not cleaned:
            return []

        query_embedding = self._embedder.embed_query(cleaned)
        if filters is not None and not filters.is_empty:
            results = await self._chunk_repository.search_similar(
                query_embedding,
                top_k=top_k,
                document_ids=document_ids,
                only_completed_documents=only_completed_documents,
                filters=filters,
            )
        else:
            results = await self._chunk_repository.search_similar(
                query_embedding,
                top_k=top_k,
                document_ids=document_ids,
                only_completed_documents=only_completed_documents,
            )

        return [
            VectorSearchHit(
                chunk_id=item.chunk_id,
                document_id=item.document_id,
                filename=item.filename,
                content=item.content,
                page_number=item.page_number,
                chunk_index=item.chunk_index,
                token_count=item.token_count,
                similarity=item.similarity,
                distance=item.distance,
                rank=rank,
                section_title=item.section_title,
                section_level=item.section_level,
            )
            for rank, item in enumerate(results, start=1)
        ]
