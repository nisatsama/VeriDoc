"""Unit tests for Redis fail-open cache, namespace invalidation, and CachedQueryEmbedder."""

from __future__ import annotations

from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from app.core.cache import InMemoryTTLCache, RedisCacheBackend, build_cache_key
from app.core.constants import DocumentStatus
from app.ingestion.embeddings import CachedQueryEmbedder
from app.repositories.chunk_repository import ChunkRepository
from app.retrieval.cache import RetrievalCache
from app.retrieval.models import LexicalSearchHit, RetrievalFilters, RetrievalMode, VectorSearchHit
from app.services.retrieval_service import RetrievalService
from redis.exceptions import RedisError


@pytest.mark.unit
async def test_redis_cache_fails_open_on_redis_errors() -> None:
    """Transient Redis errors degrade gracefully to cache misses without raising."""

    class _BrokenRedis:
        async def get(self, _k: str) -> None:
            raise RedisError("connection lost")

        async def set(self, _k: str, _v: str, *, ex: int) -> None:  # noqa: ARG002
            raise RedisError("connection lost")

        async def incr(self, _k: str) -> int:
            raise RedisError("connection lost")

    backend = RedisCacheBackend(_BrokenRedis())
    assert await backend.get_json("k") is None
    await backend.set_json("k", {"a": 1}, ttl_seconds=60)
    assert await backend.get_version() == 0
    assert await backend.bump_version() == 0


@pytest.mark.unit
async def test_in_memory_cache_lru_eviction_and_version_isolation() -> None:
    cache = InMemoryTTLCache(max_entries=2)
    await cache.set_json("k1", {"v": 1}, ttl_seconds=60)
    await cache.set_json("k2", {"v": 2}, ttl_seconds=60)
    # Touch k1 so k2 is evicted when k3 arrives.
    assert await cache.get_json("k1") == {"v": 1}
    await cache.set_json("k3", {"v": 3}, ttl_seconds=60)
    assert await cache.get_json("k2") is None
    assert await cache.get_json("k1") == {"v": 1}
    assert await cache.get_json("k3") == {"v": 3}

    key_a = build_cache_key("retrieval", {"q": "test"}, namespace="tenant_a")
    key_b = build_cache_key("retrieval", {"q": "test"}, namespace="tenant_b")
    assert key_a != key_b

    assert await cache.bump_version("tenant_a") == 1
    assert await cache.get_version("tenant_a") == 1
    assert await cache.get_version("tenant_b") == 0


@pytest.mark.unit
def test_cached_query_embedder_hits_normalizes_and_evicts() -> None:
    calls: list[str] = []

    class _CountingEmbedder:
        model_name = "test-model"
        dimension = 3

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [[1.0, 0.0, 0.0] for _ in texts]

        def embed_query(self, query: str) -> list[float]:
            calls.append(query)
            return [1.0, 0.0, float(len(calls))]

    embedder = CachedQueryEmbedder(_CountingEmbedder(), max_entries=2, ttl_seconds=60.0)
    v1 = embedder.embed_query("  paid   leave ")
    v2 = embedder.embed_query("paid leave")
    assert v1 == v2
    assert len(calls) == 1
    assert embedder.cache_hits == 1
    assert embedder.cache_misses == 1

    # Evict oldest entry once max_entries is exceeded.
    embedder.embed_query("second query")
    embedder.embed_query("third query")
    embedder.embed_query("paid leave")
    assert len(calls) == 4


@pytest.mark.unit
async def test_retrieval_cache_hits_respects_filters_and_invalidates_on_bump() -> None:
    doc_id = uuid4()
    chunk_id = uuid4()
    search_calls = 0

    class _DocRepo:
        async def get_by_ids(self, ids: list[UUID]) -> list[SimpleNamespace]:
            return [SimpleNamespace(id=i, status=DocumentStatus.COMPLETED.value) for i in ids]

    class _Lex:
        async def search(
            self,
            _q: str,
            *,
            top_k: int = 20,  # noqa: ARG002
            document_ids: list[UUID] | None = None,  # noqa: ARG002
            only_completed_documents: bool = True,  # noqa: ARG002
            filters: RetrievalFilters | None = None,  # noqa: ARG002
        ) -> list[LexicalSearchHit]:
            nonlocal search_calls
            search_calls += 1
            return [
                LexicalSearchHit(
                    chunk_id=chunk_id,
                    document_id=doc_id,
                    filename="hr.pdf",
                    content="Employees get 24 PTO days.",
                    page_number=1,
                    chunk_index=0,
                    token_count=5,
                    score=1.4,
                    rank=1,
                    section_title="PTO",
                    section_level=1,
                )
            ]

    class _Vec:
        async def search(
            self,
            _q: str,
            *,
            top_k: int = 20,  # noqa: ARG002
            document_ids: list[UUID] | None = None,  # noqa: ARG002
            only_completed_documents: bool = True,  # noqa: ARG002
            filters: RetrievalFilters | None = None,  # noqa: ARG002
        ) -> list[VectorSearchHit]:
            return []

    from app.core.config import Settings

    cache = RetrievalCache(InMemoryTTLCache(), ttl_seconds=300)
    svc = RetrievalService(
        document_repository=_DocRepo(),  # type: ignore[arg-type]
        lexical_searcher=_Lex(),
        vector_searcher=_Vec(),
        settings=Settings(_env_file=None),  # type: ignore[call-arg]
        cache=cache,
    )

    first = await svc.retrieve("pto", document_ids=[doc_id], mode=RetrievalMode.LEXICAL)
    second = await svc.retrieve("  PTO  ", document_ids=[doc_id], mode=RetrievalMode.LEXICAL)
    assert first.cache_hit is False
    assert second.cache_hit is True
    assert second.chunks[0].section_title == "PTO"
    assert search_calls == 1

    # Different filter produces a distinct cache key (cache miss).
    filtered = await svc.retrieve(
        "pto",
        document_ids=[doc_id],
        mode=RetrievalMode.LEXICAL,
        filters=RetrievalFilters.from_sequences(categories=["hr_policy"]),
    )
    assert filtered.cache_hit is False
    assert search_calls == 2

    # Corpus version bump invalidates stale entries in O(1).
    await cache.invalidate_namespace()
    after_bump = await svc.retrieve("pto", document_ids=[doc_id], mode=RetrievalMode.LEXICAL)
    assert after_bump.cache_hit is False
    assert search_calls == 3


@pytest.mark.unit
def test_chunk_repository_validates_ef_search_bounds() -> None:
    with pytest.raises(ValueError, match="ef_search"):
        ChunkRepository(session=None, ef_search=0)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="ef_search"):
        ChunkRepository(session=None, ef_search=1001)  # type: ignore[arg-type]
