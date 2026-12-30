"""Unit tests for lexical helpers, vector search wrapper, RRF fusion, reranker, and service."""

import math
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from app.core.config import Settings
from app.core.constants import DocumentStatus, ErrorCode
from app.core.exceptions import BadRequestError, NotFoundError, RerankerError
from app.repositories.chunk_repository import ChunkSearchResult
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.keyword_search import (
    build_websearch_or_query,
    escape_like_pattern,
    extract_exact_identifiers,
)
from app.retrieval.models import (
    LexicalSearchHit,
    RetrievalFilters,
    RetrievalMode,
    RetrievedChunk,
    VectorSearchHit,
)
from app.retrieval.reranker import CrossEncoderReranker, NoOpReranker
from app.retrieval.vector_search import PgVectorSearcher
from app.services.retrieval_service import RetrievalService


@pytest.mark.unit
def test_extract_exact_identifiers_recognizes_technical_patterns() -> None:
    """Identifier extractor captures codes, versions, paths, filenames, and error codes."""
    query = (
        "Check policy HR-2026-014 section 4.2.1 for DOCUMENT_NOT_FOUND "
        "on /api/v1/documents/upload in hr_policy_2026.pdf (v2.1.0, EMP-1045)?"
    )
    extracted = extract_exact_identifiers(query)
    assert extracted == [
        "HR-2026-014",
        "4.2.1",
        "DOCUMENT_NOT_FOUND",
        "/api/v1/documents/upload",
        "hr_policy_2026.pdf",
        "v2.1.0",
        "EMP-1045",
    ]
    assert extract_exact_identifiers("When can an employee start taking paid leave?") == []


@pytest.mark.unit
def test_escape_like_pattern_and_build_websearch_or_query() -> None:
    """LIKE escaping protects wildcards and OR-query builder strips boolean noise."""
    assert escape_like_pattern(r"100%_path\test") == r"100\%\_path\\test"
    assert (
        build_websearch_or_query("What is HR-2026-014 OR /api/v1/documents/upload?")
        == "What OR is OR HR-2026-014 OR /api/v1/documents/upload"
    )
    assert build_websearch_or_query("??? --- !!!") == ""


@pytest.mark.unit
def test_rrf_combines_and_deduplicates_deterministically() -> None:
    """RRF merges both lists, boosts overlap, deduplicates, and computes exact scores."""
    doc_id = uuid4()
    c_both = uuid4()
    c_lex_only = uuid4()
    c_vec_only = uuid4()

    lexical = [
        LexicalSearchHit(
            chunk_id=c_lex_only,
            document_id=doc_id,
            filename="a.pdf",
            content="HR-2026-014 exact",
            page_number=1,
            chunk_index=0,
            token_count=3,
            score=2.5,
            rank=1,
            matched_identifiers=("HR-2026-014",),
        ),
        LexicalSearchHit(
            chunk_id=c_both,
            document_id=doc_id,
            filename="a.pdf",
            content="Both lexical and semantic",
            page_number=2,
            chunk_index=1,
            token_count=4,
            score=1.2,
            rank=2,
        ),
        # Duplicate entry in lexical list should be ignored rather than double-counted.
        LexicalSearchHit(
            chunk_id=c_both,
            document_id=doc_id,
            filename="a.pdf",
            content="Both lexical and semantic",
            page_number=2,
            chunk_index=1,
            token_count=4,
            score=0.5,
            rank=3,
        ),
    ]
    vector = [
        VectorSearchHit(
            chunk_id=c_both,
            document_id=doc_id,
            filename="a.pdf",
            content="Both lexical and semantic",
            page_number=2,
            chunk_index=1,
            token_count=4,
            similarity=0.92,
            distance=0.08,
            rank=1,
        ),
        VectorSearchHit(
            chunk_id=c_vec_only,
            document_id=doc_id,
            filename="a.pdf",
            content="Pure semantic hit",
            page_number=3,
            chunk_index=2,
            token_count=3,
            similarity=0.81,
            distance=0.19,
            rank=2,
        ),
    ]

    fused = reciprocal_rank_fusion(lexical, vector, rrf_k=60, top_k=5)
    assert [c.chunk_id for c in fused] == [c_both, c_lex_only, c_vec_only]
    assert len({c.chunk_id for c in fused}) == 3

    expected_both = (1.0 / (60 + 2)) + (1.0 / (60 + 1))
    assert math.isclose(fused[0].rrf_score, expected_both, rel_tol=1e-9)
    assert fused[0].lexical_rank == 2
    assert fused[0].vector_rank == 1
    assert fused[0].page_number == 2
    assert fused[0].chunk_index == 1

    assert len(reciprocal_rank_fusion(lexical, vector, rrf_k=60, top_k=2)) == 2
    assert reciprocal_rank_fusion([], [], rrf_k=60) == []


@pytest.mark.unit
async def test_pgvector_searcher_embeds_query_and_maps_ranks() -> None:
    """PgVectorSearcher delegates to embedder and ChunkRepository cleanly."""
    doc_id = uuid4()
    chunk_id = uuid4()

    class _FakeEmbedder:
        model_name = "fake"
        dimension = 384

        def embed_documents(self, texts: list[str]) -> list[list[float]]:  # noqa: ARG002
            return []

        def embed_query(self, query: str) -> list[float]:
            assert query == "paid leave"
            return [1.0] + [0.0] * 383

    class _FakeChunkRepo:
        async def search_similar(
            self,
            query_embedding: list[float],
            *,
            top_k: int = 5,
            document_ids: list[UUID] | None = None,  # noqa: ARG002
            only_completed_documents: bool = True,  # noqa: ARG002
        ) -> list[ChunkSearchResult]:
            assert len(query_embedding) == 384
            assert top_k == 3
            return [
                ChunkSearchResult(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    filename="hr.pdf",
                    content="Eligible after 12 months.",
                    page_number=4,
                    chunk_index=7,
                    token_count=4,
                    distance=0.1,
                    similarity=0.9,
                )
            ]

    searcher = PgVectorSearcher(
        chunk_repository=_FakeChunkRepo(),  # type: ignore[arg-type]
        embedder=_FakeEmbedder(),
    )
    assert await searcher.search("   ", top_k=3) == []

    hits = await searcher.search("  paid leave ", top_k=3)
    assert len(hits) == 1
    assert hits[0].rank == 1
    assert hits[0].similarity == 0.9
    assert hits[0].page_number == 4


@pytest.mark.unit
def test_optional_rerankers_preserve_or_rescore_candidates() -> None:
    """NoOpReranker passes through; CrossEncoderReranker rescores with injected model."""
    doc_id = uuid4()
    c1 = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        filename="a.pdf",
        content="first",
        page_number=1,
        chunk_index=0,
        token_count=1,
        rrf_score=0.03,
    )
    c2 = RetrievedChunk(
        chunk_id=uuid4(),
        document_id=doc_id,
        filename="a.pdf",
        content="second",
        page_number=1,
        chunk_index=1,
        token_count=1,
        rrf_score=0.02,
    )

    assert NoOpReranker().rerank("q", [c1, c2], top_k=1) == [c1]

    class _FakeCrossEncoder:
        def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
            assert pairs == [("q", "first"), ("q", "second")]
            return [0.15, 0.95]

    reranked = CrossEncoderReranker(model=_FakeCrossEncoder()).rerank("q", [c1, c2], top_k=2)
    assert [c.content for c in reranked] == ["second", "first"]
    assert reranked[0].rerank_score == 0.95


@pytest.mark.unit
async def test_retrieval_service_validates_queries_and_document_filters() -> None:
    """RetrievalService handles blank queries, missing/non-ready docs, and disabled reranker."""
    ready_id = uuid4()
    queued_id = uuid4()
    missing_id = uuid4()

    class _FakeDocRepo:
        def __init__(self, completed_count: int = 1) -> None:
            self._completed_count = completed_count

        async def count_by_status(self, status: DocumentStatus) -> int:
            assert status == DocumentStatus.COMPLETED
            return self._completed_count

        async def get_by_ids(self, document_ids: list[UUID]) -> list[SimpleNamespace]:
            rows = {
                ready_id: SimpleNamespace(id=ready_id, status=DocumentStatus.COMPLETED.value),
                queued_id: SimpleNamespace(id=queued_id, status=DocumentStatus.QUEUED.value),
            }
            return [rows[did] for did in document_ids if did in rows]

    class _EmptyLexical:
        async def search(self, *_args: object, **_kwargs: object) -> list[LexicalSearchHit]:
            return []

    class _EmptyVector:
        async def search(self, *_args: object, **_kwargs: object) -> list[VectorSearchHit]:
            return []

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    service = RetrievalService(
        document_repository=_FakeDocRepo(),  # type: ignore[arg-type]
        lexical_searcher=_EmptyLexical(),
        vector_searcher=_EmptyVector(),
        settings=settings,
    )

    with pytest.raises(BadRequestError):
        await service.retrieve("   ")

    with pytest.raises(BadRequestError):
        await service.retrieve("valid query", top_k=0)

    with pytest.raises(NotFoundError) as missing_exc:
        await service.retrieve("valid query", document_ids=[ready_id, missing_id])
    assert missing_exc.value.code == ErrorCode.DOCUMENT_NOT_FOUND

    with pytest.raises(BadRequestError) as not_ready_exc:
        await service.retrieve("valid query", document_ids=[ready_id, queued_id])
    assert not_ready_exc.value.code == ErrorCode.DOCUMENT_NOT_READY

    no_docs_service = RetrievalService(
        document_repository=_FakeDocRepo(completed_count=0),  # type: ignore[arg-type]
        lexical_searcher=_EmptyLexical(),
        vector_searcher=_EmptyVector(),
        settings=settings,
    )
    with pytest.raises(BadRequestError) as no_ready_exc:
        await no_docs_service.retrieve("valid query")
    assert no_ready_exc.value.code == ErrorCode.NO_READY_DOCUMENTS

    empty_res = await service.retrieve("no hits query", document_ids=[ready_id, ready_id])
    assert empty_res.chunks == []
    assert empty_res.reranked is False

    with pytest.raises(BadRequestError) as rerank_exc:
        await service.retrieve("valid query", document_ids=[ready_id], use_reranker=True)
    assert rerank_exc.value.code == ErrorCode.RERANKER_DISABLED


@pytest.mark.unit
async def test_retrieval_service_invokes_reranker_when_requested_and_enabled() -> None:
    """RetrievalService passes candidate_k fused hits to reranker and flags reranked=True."""
    ready_id = uuid4()
    c1 = uuid4()
    c2 = uuid4()

    class _FakeDocRepo:
        async def get_by_ids(self, document_ids: list[UUID]) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(id=did, status=DocumentStatus.COMPLETED.value)
                for did in document_ids
                if did == ready_id
            ]

    class _TwoHitLexical:
        async def search(self, *_args: object, **_kwargs: object) -> list[LexicalSearchHit]:
            return [
                LexicalSearchHit(
                    chunk_id=c1,
                    document_id=ready_id,
                    filename="doc.pdf",
                    content="first",
                    page_number=1,
                    chunk_index=0,
                    token_count=1,
                    score=1.0,
                    rank=1,
                ),
                LexicalSearchHit(
                    chunk_id=c2,
                    document_id=ready_id,
                    filename="doc.pdf",
                    content="second",
                    page_number=1,
                    chunk_index=1,
                    token_count=1,
                    score=0.5,
                    rank=2,
                ),
            ]

    class _EmptyVector:
        async def search(self, *_args: object, **_kwargs: object) -> list[VectorSearchHit]:
            return []

    class _ReverseReranker:
        def __init__(self) -> None:
            self.called = False

        def rerank(
            self,
            query: str,  # noqa: ARG002
            candidates: list[RetrievedChunk],
            *,
            top_k: int,
        ) -> list[RetrievedChunk]:
            self.called = True
            return list(reversed(candidates))[:top_k]

    reranker = _ReverseReranker()
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    service = RetrievalService(
        document_repository=_FakeDocRepo(),  # type: ignore[arg-type]
        lexical_searcher=_TwoHitLexical(),
        vector_searcher=_EmptyVector(),
        settings=settings,
        reranker=reranker,  # type: ignore[arg-type]
    )

    result = await service.retrieve("query", document_ids=[ready_id], top_k=2, use_reranker=True)
    assert reranker.called is True
    assert result.reranked is True
    assert [c.chunk_id for c in result.chunks] == [c2, c1]
    assert result.mode == RetrievalMode.HYBRID_RERANK
    assert result.candidate_count == 2
    assert result.timings.total_ms >= 0.0


@pytest.mark.unit
async def test_retrieval_modes_metadata_filters_and_reranker_errors() -> None:
    """Selectable modes skip unused channels, pass filters, and surface RerankerError."""
    ready_id = uuid4()
    c_lex = uuid4()
    c_vec = uuid4()
    seen_filters: list[RetrievalFilters | None] = []
    calls: list[str] = []

    class _FakeDocRepo:
        async def get_by_ids(self, document_ids: list[UUID]) -> list[SimpleNamespace]:
            return [
                SimpleNamespace(id=did, status=DocumentStatus.COMPLETED.value)
                for did in document_ids
            ]

    class _TrackingLexical:
        async def search(
            self,
            _query: str,
            *,
            top_k: int = 20,  # noqa: ARG002
            document_ids: list[UUID] | None = None,  # noqa: ARG002
            only_completed_documents: bool = True,  # noqa: ARG002
            filters: RetrievalFilters | None = None,
        ) -> list[LexicalSearchHit]:
            calls.append("lexical")
            seen_filters.append(filters)
            return [
                LexicalSearchHit(
                    chunk_id=c_lex,
                    document_id=ready_id,
                    filename="a.pdf",
                    content="lex text",
                    page_number=1,
                    chunk_index=0,
                    token_count=2,
                    score=1.5,
                    rank=1,
                    section_title="Leave Policy",
                    section_level=1,
                )
            ]

    class _TrackingVector:
        async def search(
            self,
            _query: str,
            *,
            top_k: int = 20,  # noqa: ARG002
            document_ids: list[UUID] | None = None,  # noqa: ARG002
            only_completed_documents: bool = True,  # noqa: ARG002
            filters: RetrievalFilters | None = None,
        ) -> list[VectorSearchHit]:
            calls.append("vector")
            seen_filters.append(filters)
            return [
                VectorSearchHit(
                    chunk_id=c_vec,
                    document_id=ready_id,
                    filename="b.pdf",
                    content="vec text",
                    page_number=1,
                    chunk_index=0,
                    token_count=2,
                    similarity=0.88,
                    distance=0.12,
                    rank=1,
                    section_title="Overview",
                    section_level=2,
                )
            ]

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    service = RetrievalService(
        document_repository=_FakeDocRepo(),  # type: ignore[arg-type]
        lexical_searcher=_TrackingLexical(),
        vector_searcher=_TrackingVector(),
        settings=settings,
    )
    filters = RetrievalFilters.from_sequences(
        categories=["HR_POLICY", "hr_policy"],
        source_formats=["PDF"],
        section_query=" Leave ",
    )
    assert filters.categories == ("hr_policy",)
    assert filters.source_formats == ("pdf",)
    assert filters.section_query == "Leave"

    lex_res = await service.retrieve(
        "leave",
        document_ids=[ready_id],
        mode=RetrievalMode.LEXICAL,
        filters=filters,
    )
    assert calls == ["lexical"]
    assert lex_res.chunks[0].section_title == "Leave Policy"
    assert lex_res.chunks[0].section_level == 1
    assert seen_filters[-1] == filters

    calls.clear()
    vec_res = await service.retrieve(
        "leave",
        document_ids=[ready_id],
        mode=RetrievalMode.VECTOR,
        filters=filters,
    )
    assert calls == ["vector"]
    assert vec_res.chunks[0].section_title == "Overview"

    # CrossEncoderReranker raises typed RerankerError on load/inference/length failure.
    broken_loader = CrossEncoderReranker(
        model_loader=lambda _m, _d: (_ for _ in ()).throw(RuntimeError("hub down"))
    )
    with pytest.raises(RerankerError) as load_exc:
        broken_loader.rerank("q", vec_res.chunks, top_k=1)
    assert load_exc.value.code == ErrorCode.RERANKER_ERROR

    class _ShortScoresModel:
        def predict(self, _pairs: list[tuple[str, str]]) -> list[float]:
            return []

    with pytest.raises(RerankerError):
        CrossEncoderReranker(model=_ShortScoresModel()).rerank("q", vec_res.chunks, top_k=1)
