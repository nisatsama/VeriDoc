"""Integration tests for ChunkRepository persistence and pgvector cosine similarity."""

import math
import uuid

import pytest
from app.core.constants import DocumentStatus
from app.db.models.document import Document
from app.ingestion.chunker import DocumentChunkData
from app.repositories.chunk_repository import ChunkRepository
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker


def _unit_vector(dim0: float = 0.0, dim1: float = 0.0, dim2: float = 0.0) -> list[float]:
    """Construct a normalized 384-dim vector from leading components."""
    vec = [0.0] * 384
    vec[0] = dim0
    vec[1] = dim1
    vec[2] = dim2
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


async def _insert_document(
    session: AsyncSession,
    *,
    filename: str,
    status: DocumentStatus,
) -> Document:
    """Insert a minimal Document row for chunk storage tests."""
    doc_id = uuid.uuid4()
    doc = Document(
        id=doc_id,
        filename=filename,
        checksum=uuid.uuid4().hex + uuid.uuid4().hex,
        storage_path=f"{doc_id}.pdf",
        file_size=1024,
        content_type="application/pdf",
        status=status.value,
        page_count=2,
    )
    session.add(doc)
    await session.commit()
    await session.refresh(doc)
    return doc


@pytest.mark.integration
async def test_replace_document_chunks_persists_and_replaces_idempotently(
    db_engine: AsyncEngine,
) -> None:
    """ChunkRepository persists 384-dim vectors and replaces existing chunks atomically."""
    factory = async_sessionmaker(bind=db_engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        doc = await _insert_document(
            session,
            filename="handbook.pdf",
            status=DocumentStatus.COMPLETED,
        )
        repo = ChunkRepository(session, embedding_dimension=384)

        initial_chunks = [
            DocumentChunkData(chunk_index=0, page_number=1, content="Leave policy.", token_count=2),
            DocumentChunkData(
                chunk_index=1, page_number=2, content="Expense limits.", token_count=2
            ),
        ]
        initial_vecs = [_unit_vector(1.0, 0.0), _unit_vector(0.0, 1.0)]

        saved = await repo.replace_document_chunks(doc.id, initial_chunks, initial_vecs)
        assert len(saved) == 2
        assert await repo.count_chunks_by_document(doc.id) == 2

        replacement_chunks = [
            DocumentChunkData(
                chunk_index=0,
                page_number=1,
                content="Updated leave policy.",
                token_count=3,
            )
        ]
        await repo.replace_document_chunks(doc.id, replacement_chunks, [_unit_vector(0.6, 0.8)])

        persisted = await repo.get_chunks_by_document(doc.id)
        assert len(persisted) == 1
        assert persisted[0].content == "Updated leave policy."
        assert len(persisted[0].embedding) == 384


@pytest.mark.integration
async def test_replace_document_chunks_validates_inputs(db_engine: AsyncEngine) -> None:
    """ChunkRepository rejects mismatched lengths or wrong vector dimensions."""
    factory = async_sessionmaker(bind=db_engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        doc = await _insert_document(
            session,
            filename="validation.pdf",
            status=DocumentStatus.COMPLETED,
        )
        repo = ChunkRepository(session, embedding_dimension=384)
        chunks = [DocumentChunkData(chunk_index=0, page_number=1, content="Text", token_count=1)]

        with pytest.raises(ValueError):
            await repo.replace_document_chunks(doc.id, chunks, [])

        with pytest.raises(ValueError):
            await repo.replace_document_chunks(doc.id, chunks, [[1.0] * 128])


@pytest.mark.integration
async def test_pgvector_cosine_similarity_ranking_and_filters(db_engine: AsyncEngine) -> None:
    """search_similar orders results by cosine similarity and respects filters."""
    factory = async_sessionmaker(bind=db_engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        doc_a = await _insert_document(
            session, filename="policy_a.pdf", status=DocumentStatus.COMPLETED
        )
        doc_b = await _insert_document(
            session, filename="policy_b.pdf", status=DocumentStatus.COMPLETED
        )
        doc_queued = await _insert_document(
            session, filename="pending.pdf", status=DocumentStatus.QUEUED
        )

        repo = ChunkRepository(session, embedding_dimension=384)

        await repo.replace_document_chunks(
            doc_a.id,
            [
                DocumentChunkData(
                    chunk_index=0, page_number=1, content="Exact match", token_count=2
                ),
                DocumentChunkData(chunk_index=1, page_number=2, content="Unrelated", token_count=1),
            ],
            [_unit_vector(1.0, 0.0, 0.0), _unit_vector(0.0, 0.0, 1.0)],
        )
        await repo.replace_document_chunks(
            doc_b.id,
            [
                DocumentChunkData(
                    chunk_index=0, page_number=3, content="Partial match", token_count=2
                ),
            ],
            [_unit_vector(0.8, 0.6, 0.0)],
        )
        await repo.replace_document_chunks(
            doc_queued.id,
            [
                DocumentChunkData(
                    chunk_index=0, page_number=1, content="Queued match", token_count=2
                ),
            ],
            [_unit_vector(1.0, 0.0, 0.0)],
        )

        query_vec = _unit_vector(1.0, 0.0, 0.0)
        hits = await repo.search_similar(query_vec, top_k=5)

        assert [h.content for h in hits] == ["Exact match", "Partial match", "Unrelated"]
        assert math.isclose(hits[0].similarity, 1.0, abs_tol=1e-5)
        assert math.isclose(hits[1].similarity, 0.8, abs_tol=1e-5)
        assert math.isclose(hits[2].similarity, 0.0, abs_tol=1e-5)
        assert hits[0].filename == "policy_a.pdf"
        assert hits[0].page_number == 1
        assert hits[1].filename == "policy_b.pdf"
        assert hits[1].page_number == 3

        scoped_hits = await repo.search_similar(query_vec, top_k=5, document_ids=[doc_b.id])
        assert [h.content for h in scoped_hits] == ["Partial match"]

        all_status_hits = await repo.search_similar(
            query_vec,
            top_k=5,
            only_completed_documents=False,
        )
        assert any(h.content == "Queued match" for h in all_status_hits)
