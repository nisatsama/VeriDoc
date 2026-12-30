"""Data access repository for document chunks and pgvector similarity search."""

from collections.abc import Sequence
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import delete, func, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import DocumentStatus
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document
from app.ingestion.chunker import DocumentChunkData
from app.retrieval.models import RetrievalFilters


@dataclass(frozen=True, slots=True)
class PersistedChunkRecord:
    """Authoritative persisted chunk and parent document metadata from PostgreSQL."""

    chunk_id: UUID
    document_id: UUID
    document_status: str
    filename: str
    page_number: int
    chunk_index: int
    content: str


@dataclass(frozen=True, slots=True)
class ChunkSearchResult:
    """Chunk hit returned from pgvector cosine similarity search."""

    chunk_id: UUID
    document_id: UUID
    filename: str
    content: str
    page_number: int
    chunk_index: int
    token_count: int | None
    distance: float
    similarity: float
    section_title: str | None = None
    section_level: int | None = None


class ChunkRepository:
    """Persists chunk embeddings and executes pgvector similarity queries."""

    def __init__(
        self,
        session: AsyncSession,
        *,
        embedding_dimension: int = 384,
        ef_search: int | None = None,
    ) -> None:
        self._session = session
        self._embedding_dimension = embedding_dimension
        if ef_search is not None and (ef_search < 1 or ef_search > 1000):
            raise ValueError("ef_search must be between 1 and 1000")
        self._ef_search = ef_search

    async def replace_document_chunks(
        self,
        document_id: UUID,
        chunks: Sequence[DocumentChunkData],
        embeddings: Sequence[Sequence[float]],
    ) -> list[DocumentChunk]:
        """Atomically replace all chunks for a document with new chunks and embeddings."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) must match embedding count ({len(embeddings)})."
            )

        for idx, vector in enumerate(embeddings):
            if len(vector) != self._embedding_dimension:
                raise ValueError(
                    f"Embedding at index {idx} has dimension {len(vector)}; "
                    f"expected {self._embedding_dimension}."
                )

        await self._session.execute(
            delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
        )

        rows: list[DocumentChunk] = []
        for chunk, vector in zip(chunks, embeddings, strict=True):
            row = DocumentChunk(
                document_id=document_id,
                content=chunk.content,
                page_number=chunk.page_number,
                chunk_index=chunk.chunk_index,
                token_count=chunk.token_count,
                embedding=[float(x) for x in vector],
            )
            self._session.add(row)
            rows.append(row)

        await self._session.commit()
        for row in rows:
            await self._session.refresh(row)
        return rows

    async def get_chunks_by_document(self, document_id: UUID) -> list[DocumentChunk]:
        """Return all persisted chunks for a document ordered by chunk_index."""
        stmt = (
            select(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index.asc())
        )
        return list((await self._session.execute(stmt)).scalars().all())

    async def get_chunks_with_documents_by_ids(
        self,
        chunk_ids: Sequence[UUID],
    ) -> dict[UUID, PersistedChunkRecord]:
        """Fetch authoritative chunk and document metadata from PostgreSQL by chunk UUIDs."""
        if not chunk_ids:
            return {}
        unique_ids = list(dict.fromkeys(chunk_ids))
        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                Document.status,
                Document.filename,
                DocumentChunk.page_number,
                DocumentChunk.chunk_index,
                DocumentChunk.content,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(DocumentChunk.id.in_(unique_ids))
        )
        if self._ef_search is not None and self._ef_search != 40:
            # Validated integer literal avoids SQL injection and scopes tuning to the transaction.
            await self._session.execute(text(f"SET LOCAL hnsw.ef_search = {int(self._ef_search)}"))

        rows = (await self._session.execute(stmt)).all()
        return {
            row.id: PersistedChunkRecord(
                chunk_id=row.id,
                document_id=row.document_id,
                document_status=row.status,
                filename=row.filename,
                page_number=row.page_number,
                chunk_index=row.chunk_index,
                content=row.content,
            )
            for row in rows
        }

    async def count_chunks_by_document(self, document_id: UUID) -> int:
        """Return total persisted chunks for a document."""
        stmt = select(func.count(DocumentChunk.id)).where(DocumentChunk.document_id == document_id)
        return int((await self._session.execute(stmt)).scalar_one())

    async def search_similar(
        self,
        query_embedding: Sequence[float],
        *,
        top_k: int = 5,
        document_ids: Sequence[UUID] | None = None,
        only_completed_documents: bool = True,
        filters: RetrievalFilters | None = None,
        owner_id: str | None = None,
    ) -> list[ChunkSearchResult]:
        """Return top-k chunks ordered by pgvector cosine distance ascending."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if len(query_embedding) != self._embedding_dimension:
            raise ValueError(
                f"Query embedding dimension {len(query_embedding)} does not match "
                f"expected {self._embedding_dimension}."
            )

        query_vec = [float(x) for x in query_embedding]
        distance_expr = DocumentChunk.embedding.cosine_distance(query_vec).label("distance")

        stmt = (
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                Document.filename,
                DocumentChunk.content,
                DocumentChunk.page_number,
                DocumentChunk.chunk_index,
                DocumentChunk.token_count,
                DocumentChunk.section_title,
                DocumentChunk.section_level,
                distance_expr,
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .order_by(distance_expr.asc(), DocumentChunk.chunk_index.asc())
            .limit(top_k)
        )

        if only_completed_documents:
            stmt = stmt.where(Document.status == DocumentStatus.COMPLETED.value)

        if document_ids:
            stmt = stmt.where(DocumentChunk.document_id.in_(list(document_ids)))

        if owner_id is not None:
            stmt = stmt.where(Document.owner_id == owner_id)

        if filters is not None and not filters.is_empty:
            if filters.categories:
                stmt = stmt.where(func.lower(Document.category).in_(list(filters.categories)))
            if filters.source_formats:
                stmt = stmt.where(
                    func.lower(Document.source_format).in_(list(filters.source_formats))
                )
            if filters.languages:
                stmt = stmt.where(func.lower(Document.language).in_(list(filters.languages)))
            if filters.section_query:
                escaped = (
                    filters.section_query.replace("\\", "\\\\")
                    .replace("%", "\\%")
                    .replace("_", "\\_")
                )
                stmt = stmt.where(DocumentChunk.section_title.ilike(f"%{escaped}%", escape="\\"))

        if self._ef_search is not None and self._ef_search != 40:
            # Validated integer literal avoids SQL injection and scopes tuning to the transaction.
            await self._session.execute(text(f"SET LOCAL hnsw.ef_search = {int(self._ef_search)}"))

        rows = (await self._session.execute(stmt)).all()
        return [
            ChunkSearchResult(
                chunk_id=row.id,
                document_id=row.document_id,
                filename=row.filename,
                content=row.content,
                page_number=row.page_number,
                chunk_index=row.chunk_index,
                token_count=row.token_count,
                distance=float(row.distance),
                similarity=1.0 - float(row.distance),
                section_title=row.section_title,
                section_level=row.section_level,
            )
            for row in rows
        ]
