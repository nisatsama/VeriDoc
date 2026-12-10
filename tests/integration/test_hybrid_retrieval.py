"""Integration tests for PostgreSQL FTS, pgvector semantic search, and RRF retrieval."""

import math
import uuid

import pytest
from app.core.config import Settings
from app.core.constants import DocumentStatus, Environment, ErrorCode, LogFormat
from app.core.exceptions import BadRequestError, NotFoundError
from app.ingestion.chunker import DocumentChunkData
from app.ingestion.embeddings import SentenceTransformerEmbedder
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.retrieval.keyword_search import PostgresLexicalSearcher
from app.retrieval.vector_search import PgVectorSearcher
from app.services.retrieval_service import RetrievalService
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker


def _unit_vec(index: int, weight_secondary: tuple[int, float] | None = None) -> list[float]:
    """Build a deterministic 384-dim unit vector."""
    vec = [0.0] * 384
    vec[index] = 1.0
    if weight_secondary is not None:
        sec_idx, sec_val = weight_secondary
        vec[sec_idx] = sec_val
    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec]


class _KeywordQueryEmbedder:
    """Deterministic test embedder mapping concepts to orthogonal subspaces."""

    model_name = "deterministic-hybrid-test"
    dimension = 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, query: str) -> list[float]:
        lowered = query.lower()
        if "vacation" in lowered or "paid time off" in lowered or "leave" in lowered:
            return _unit_vec(0)
        if "backup" in lowered:
            return _unit_vec(1)
        return _unit_vec(10)


async def _create_doc(
    session: AsyncSession,
    *,
    filename: str,
    status: DocumentStatus,
) -> uuid.UUID:
    doc_id = uuid.uuid4()
    from app.db.models.document import Document

    session.add(
        Document(
            id=doc_id,
            filename=filename,
            checksum=uuid.uuid4().hex + uuid.uuid4().hex,
            storage_path=f"{doc_id}.pdf",
            file_size=512,
            content_type="application/pdf",
            status=status.value,
            page_count=3,
        )
    )
    await session.commit()
    return doc_id


@pytest.mark.integration
async def test_hybrid_retrieval_combines_exact_identifiers_and_semantic_paraphrases(
    db_engine: AsyncEngine,
) -> None:
    """Lexical finds exact IDs even with poor vector similarity; vector finds paraphrases."""
    factory = async_sessionmaker(bind=db_engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        doc_hr = await _create_doc(
            session, filename="hr_policy_2026.pdf", status=DocumentStatus.COMPLETED
        )
        doc_api = await _create_doc(
            session, filename="api_errors.pdf", status=DocumentStatus.COMPLETED
        )
        doc_pending = await _create_doc(session, filename="draft.pdf", status=DocumentStatus.QUEUED)

        chunk_repo = ChunkRepository(session, embedding_dimension=384)

        # Chunk 0: exact identifier HR-2026-014 + section 4.2.1, but poor vector alignment (dim 5).
        # Chunk 1: semantic paraphrase of vacation/paid leave (dim 0), no exact keyword match.
        await chunk_repo.replace_document_chunks(
            doc_hr,
            [
                DocumentChunkData(
                    chunk_index=0,
                    page_number=2,
                    content=(
                        "Policy HR-2026-014 section 4.2.1 covers travel allowance up to 75,000."
                    ),
                    token_count=11,
                ),
                DocumentChunkData(
                    chunk_index=1,
                    page_number=5,
                    content=(
                        "Staff members become eligible for annual paid rest after "
                        "completing twelve months of continuous employment."
                    ),
                    token_count=16,
                ),
            ],
            [_unit_vec(5), _unit_vec(0)],
        )

        # API document with exact error code, endpoint path, and filename + near-miss phrase.
        await chunk_repo.replace_document_chunks(
            doc_api,
            [
                DocumentChunkData(
                    chunk_index=0,
                    page_number=1,
                    content=(
                        "Endpoint /api/v1/documents/upload in hr_policy_2026.pdf "
                        "may return error DOCUMENT_NOT_FOUND (v2.1.0)."
                    ),
                    token_count=12,
                ),
                DocumentChunkData(
                    chunk_index=1,
                    page_number=2,
                    content="The requested document was not found in the archive.",
                    token_count=9,
                ),
            ],
            [_unit_vec(6), _unit_vec(7)],
        )

        # Pending document must NEVER appear in global retrieval.
        await chunk_repo.replace_document_chunks(
            doc_pending,
            [
                DocumentChunkData(
                    chunk_index=0,
                    page_number=1,
                    content="HR-2026-014 draft unpublished vacation rules.",
                    token_count=6,
                ),
            ],
            [_unit_vec(0)],
        )

        lexical = PostgresLexicalSearcher(session)
        vector = PgVectorSearcher(chunk_repository=chunk_repo, embedder=_KeywordQueryEmbedder())
        service = RetrievalService(
            document_repository=DocumentRepository(session),
            lexical_searcher=lexical,
            vector_searcher=vector,
            settings=Settings(
                _env_file=None,  # type: ignore[call-arg]
                app_env=Environment.TEST,
                log_format=LogFormat.JSON,
                retrieval_top_k=5,
                retrieval_candidate_k=10,
                retrieval_rrf_k=60,
            ),
        )

        # 1. Exact identifier query where vector similarity ranks HR-2026-014 poorly (0.0).
        id_result = await service.retrieve("What are the rules under HR-2026-014 section 4.2.1?")
        assert id_result.chunks
        assert "HR-2026-014" in id_result.chunks[0].content
        assert id_result.chunks[0].document_id == doc_hr
        assert id_result.chunks[0].page_number == 2
        assert id_result.chunks[0].lexical_rank == 1
        assert "HR-2026-014" in id_result.chunks[0].matched_identifiers
        assert "4.2.1" in id_result.chunks[0].matched_identifiers
        assert all(c.document_id != doc_pending for c in id_result.chunks)

        # 2. Exact error code, API path, version, and filename rank above English near-miss.
        for ident in (
            "DOCUMENT_NOT_FOUND",
            "/api/v1/documents/upload",
            "hr_policy_2026.pdf",
            "v2.1.0",
        ):
            lex_hits = await lexical.search(f"Where does {ident} appear?", top_k=5)
            assert lex_hits
            assert ident in lex_hits[0].content
            assert ident in lex_hits[0].matched_identifiers

        # 3. Paraphrased semantic query where no non-stopword stems overlap the chunk.
        sem_lex = await lexical.search("When can employees take vacation days?", top_k=5)
        assert sem_lex == []
        sem_result = await service.retrieve("When can employees take vacation days?", top_k=3)
        assert sem_result.chunks
        assert "twelve months of continuous employment" in sem_result.chunks[0].content
        assert sem_result.chunks[0].vector_rank == 1
        assert sem_result.chunks[0].lexical_rank is None
        assert sem_result.chunks[0].rrf_score > 0.0

        # 4. No chunk duplicates and document scoping works cleanly.
        scoped = await service.retrieve(
            "HR-2026-014",
            document_ids=[doc_api],
            top_k=5,
        )
        assert all(c.document_id == doc_api for c in scoped.chunks)

        # 5. Pure punctuation / stopword queries safely return empty without SQL syntax errors.
        assert await lexical.search("??? !!!", top_k=5) == []
        assert await lexical.search("the and of", top_k=5) == []

        # 6. Deleting a document removes its chunks and makes scoped retrieval return 404.
        doc_repo = DocumentRepository(session)
        to_delete = await doc_repo.get_by_id(doc_api)
        assert to_delete is not None
        await doc_repo.delete_document(to_delete)

        with pytest.raises(NotFoundError) as deleted_exc:
            await service.retrieve("DOCUMENT_NOT_FOUND", document_ids=[doc_api])
        assert deleted_exc.value.code == ErrorCode.DOCUMENT_NOT_FOUND

        with pytest.raises(BadRequestError) as pending_exc:
            await service.retrieve("draft", document_ids=[doc_pending])
        assert pending_exc.value.code == ErrorCode.DOCUMENT_NOT_READY


@pytest.mark.integration
@pytest.mark.model_integration
async def test_hybrid_retrieval_with_real_bge_embeddings_in_postgres(
    db_engine: AsyncEngine,
) -> None:
    """Verify hybrid retrieval using cached BAAI/bge-small-en-v1.5 embeddings + FTS + RRF."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_env=Environment.TEST,
        log_format=LogFormat.JSON,
    )
    embedder = SentenceTransformerEmbedder.from_settings(settings)

    factory = async_sessionmaker(bind=db_engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        doc_id = await _create_doc(
            session, filename="bge_hybrid.pdf", status=DocumentStatus.COMPLETED
        )
        chunk_repo = ChunkRepository(session, embedding_dimension=384)

        texts = [
            (
                "Employees are eligible for paid leave after completing twelve months of "
                "continuous service."
            ),
            "Policy HR-2026-014 specifies expense cap of 75,000 for domestic travel.",
            "Database backups run daily at 02:00 UTC on primary storage.",
        ]
        vectors = embedder.embed_documents(texts)
        await chunk_repo.replace_document_chunks(
            doc_id,
            [
                DocumentChunkData(chunk_index=idx, page_number=idx + 1, content=t, token_count=10)
                for idx, t in enumerate(texts)
            ],
            vectors,
        )

        service = RetrievalService(
            document_repository=DocumentRepository(session),
            lexical_searcher=PostgresLexicalSearcher(session),
            vector_searcher=PgVectorSearcher(chunk_repository=chunk_repo, embedder=embedder),
            settings=settings,
        )

        paraphrase_res = await service.retrieve(
            "When can an employee start taking paid leave?",
            top_k=3,
        )
        assert len(paraphrase_res.chunks) == 3
        assert len({c.chunk_id for c in paraphrase_res.chunks}) == 3
        assert "twelve months of continuous service" in paraphrase_res.chunks[0].content

        ident_res = await service.retrieve("What does HR-2026-014 say?", top_k=3)
        assert "HR-2026-014" in ident_res.chunks[0].content
