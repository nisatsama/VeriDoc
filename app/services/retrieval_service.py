"""Hybrid retrieval orchestration service combining FTS, pgvector, RRF, and reranking."""

import inspect
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol
from uuid import UUID

from app.core.config import Settings
from app.core.constants import DocumentStatus, ErrorCode
from app.core.exceptions import BadRequestError, NotFoundError
from app.core.metrics import metrics
from app.repositories.document_repository import DocumentRepository
from app.retrieval.cache import RetrievalCache, deserialize_chunks
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import (
    LexicalSearchHit,
    RetrievalFilters,
    RetrievalMode,
    RetrievalTimings,
    RetrievedChunk,
    VectorSearchHit,
)
from app.retrieval.reranker import RerankerProtocol


class LexicalSearcherProtocol(Protocol):
    """Protocol for lexical retrieval implementations."""

    async def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        document_ids: Sequence[UUID] | None = None,
        only_completed_documents: bool = True,
        filters: RetrievalFilters | None = None,
    ) -> list[LexicalSearchHit]:
        """Search chunks lexically."""


class VectorSearcherProtocol(Protocol):
    """Protocol for semantic retrieval implementations."""

    async def search(
        self,
        query: str,
        *,
        top_k: int = 20,
        document_ids: Sequence[UUID] | None = None,
        only_completed_documents: bool = True,
        filters: RetrievalFilters | None = None,
    ) -> list[VectorSearchHit]:
        """Search chunks semantically."""


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    """Output returned by RetrievalService.retrieve."""

    query: str
    chunks: list[RetrievedChunk]
    lexical_hit_count: int
    vector_hit_count: int
    reranked: bool = False
    mode: RetrievalMode = RetrievalMode.HYBRID
    candidate_count: int = 0
    timings: RetrievalTimings = field(default_factory=RetrievalTimings)
    cache_hit: bool = False


def _supports_kwarg(searcher: object, kwarg_name: str) -> bool:
    """Avoid passing optional kwargs to legacy stub searchers that do not declare them."""
    try:
        sig = inspect.signature(searcher.search)  # type: ignore[attr-defined]
    except (AttributeError, TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )


class RetrievalService:
    """Validates document scope and orchestrates selectable retrieval strategies."""

    def __init__(
        self,
        *,
        document_repository: DocumentRepository,
        lexical_searcher: LexicalSearcherProtocol,
        vector_searcher: VectorSearcherProtocol,
        settings: Settings,
        reranker: RerankerProtocol | None = None,
        cache: RetrievalCache | None = None,
    ) -> None:
        self._document_repository = document_repository
        self._lexical_searcher = lexical_searcher
        self._vector_searcher = vector_searcher
        self._settings = settings
        self._reranker = reranker
        self._cache = cache

    async def retrieve(
        self,
        query: str,
        *,
        document_ids: Sequence[UUID] | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        use_reranker: bool = False,
        mode: RetrievalMode | None = None,
        filters: RetrievalFilters | None = None,
        owner_id: str | None = None,
    ) -> RetrievalResult:
        """Validate query/scope and execute lexical, vector, hybrid, or reranked retrieval."""
        total_started = time.perf_counter()
        cleaned_query = query.strip()
        if not cleaned_query:
            raise BadRequestError(
                "Retrieval query must not be empty.",
                code=ErrorCode.BAD_REQUEST,
            )

        resolved_top_k = top_k if top_k is not None else self._settings.retrieval_top_k
        if resolved_top_k <= 0:
            raise BadRequestError("top_k must be positive.", code=ErrorCode.BAD_REQUEST)

        resolved_candidate_k = (
            candidate_k
            if candidate_k is not None
            else max(self._settings.retrieval_candidate_k, resolved_top_k)
        )
        if resolved_candidate_k < resolved_top_k:
            resolved_candidate_k = resolved_top_k

        resolved_mode = mode or (
            RetrievalMode.HYBRID_RERANK if use_reranker else RetrievalMode.HYBRID
        )
        want_rerank = resolved_mode == RetrievalMode.HYBRID_RERANK or use_reranker
        if want_rerank and self._reranker is None:
            raise BadRequestError(
                "Reranking was requested, but the reranker is disabled on this server.",
                code=ErrorCode.RERANKER_DISABLED,
            )

        scoped_ids = await self._validate_document_scope(document_ids, owner_id=owner_id)
        active_filters = filters if (filters is not None and not filters.is_empty) else None
        cache_namespace = owner_id or "global"

        cache_key: str | None = None
        if self._cache is not None:
            cache_key = await self._cache.build_key(
                query=cleaned_query,
                document_ids=scoped_ids,
                mode=resolved_mode,
                top_k=resolved_top_k,
                candidate_k=resolved_candidate_k,
                rrf_k=self._settings.retrieval_rrf_k,
                want_rerank=want_rerank,
                filters=active_filters,
                namespace=cache_namespace,
            )
            cached = await self._cache.get(cache_key)
            if cached is not None:
                total_ms = (time.perf_counter() - total_started) * 1000.0
                metrics.inc(
                    "veridoc_retrieval_requests_total",
                    labels={"mode": resolved_mode.value, "cache_hit": "true"},
                    help_text="Total retrieval requests executed by mode and cache outcome.",
                )
                metrics.observe(
                    "veridoc_retrieval_duration_seconds",
                    total_ms / 1000.0,
                    labels={"mode": resolved_mode.value, "cache_hit": "true"},
                    help_text="Retrieval latency in seconds.",
                )
                return RetrievalResult(
                    query=cleaned_query,
                    chunks=deserialize_chunks(cached["chunks"]),
                    lexical_hit_count=int(cached.get("lexical_hit_count", 0)),
                    vector_hit_count=int(cached.get("vector_hit_count", 0)),
                    reranked=bool(cached.get("reranked", False)),
                    mode=resolved_mode,
                    candidate_count=int(cached.get("candidate_count", 0)),
                    timings=RetrievalTimings(total_ms=round(total_ms, 3)),
                    cache_hit=True,
                )

        lexical_hits: list[LexicalSearchHit] = []
        vector_hits: list[VectorSearchHit] = []
        lexical_ms = 0.0
        vector_ms = 0.0

        if resolved_mode in (
            RetrievalMode.LEXICAL,
            RetrievalMode.HYBRID,
            RetrievalMode.HYBRID_RERANK,
        ):
            t0 = time.perf_counter()
            lexical_kwargs: dict[str, object] = {
                "top_k": resolved_candidate_k,
                "document_ids": scoped_ids,
                "only_completed_documents": True,
            }
            if active_filters is not None and _supports_kwarg(self._lexical_searcher, "filters"):
                lexical_kwargs["filters"] = active_filters
            if owner_id is not None and _supports_kwarg(self._lexical_searcher, "owner_id"):
                lexical_kwargs["owner_id"] = owner_id
            lexical_hits = await self._lexical_searcher.search(
                cleaned_query,
                **lexical_kwargs,  # type: ignore[arg-type]
            )
            lexical_ms = (time.perf_counter() - t0) * 1000.0

        if resolved_mode in (
            RetrievalMode.VECTOR,
            RetrievalMode.HYBRID,
            RetrievalMode.HYBRID_RERANK,
        ):
            t0 = time.perf_counter()
            vector_kwargs: dict[str, object] = {
                "top_k": resolved_candidate_k,
                "document_ids": scoped_ids,
                "only_completed_documents": True,
            }
            if active_filters is not None and _supports_kwarg(self._vector_searcher, "filters"):
                vector_kwargs["filters"] = active_filters
            if owner_id is not None and _supports_kwarg(self._vector_searcher, "owner_id"):
                vector_kwargs["owner_id"] = owner_id
            vector_hits = await self._vector_searcher.search(
                cleaned_query,
                **vector_kwargs,  # type: ignore[arg-type]
            )
            vector_ms = (time.perf_counter() - t0) * 1000.0

        fusion_started = time.perf_counter()
        fused_pool = reciprocal_rank_fusion(
            lexical_hits,
            vector_hits,
            rrf_k=self._settings.retrieval_rrf_k,
            top_k=resolved_candidate_k,
        )
        fusion_ms = (time.perf_counter() - fusion_started) * 1000.0
        candidate_count = len(fused_pool)

        rerank_ms = 0.0
        reranked = False
        if want_rerank and self._reranker is not None and fused_pool:
            t0 = time.perf_counter()
            final_chunks = self._reranker.rerank(cleaned_query, fused_pool, top_k=resolved_top_k)
            rerank_ms = (time.perf_counter() - t0) * 1000.0
            reranked = True
        else:
            final_chunks = fused_pool[:resolved_top_k]

        if self._cache is not None and cache_key is not None:
            await self._cache.set(
                cache_key,
                chunks=final_chunks,
                lexical_hit_count=len(lexical_hits),
                vector_hit_count=len(vector_hits),
                reranked=reranked,
                candidate_count=candidate_count,
            )

        total_ms = (time.perf_counter() - total_started) * 1000.0
        metrics.inc(
            "veridoc_retrieval_requests_total",
            labels={"mode": resolved_mode.value, "cache_hit": "false"},
            help_text="Total retrieval requests executed by mode and cache outcome.",
        )
        metrics.observe(
            "veridoc_retrieval_duration_seconds",
            total_ms / 1000.0,
            labels={"mode": resolved_mode.value, "cache_hit": "false"},
            help_text="Retrieval latency in seconds.",
        )
        return RetrievalResult(
            query=cleaned_query,
            chunks=final_chunks,
            lexical_hit_count=len(lexical_hits),
            vector_hit_count=len(vector_hits),
            reranked=reranked,
            mode=resolved_mode,
            candidate_count=candidate_count,
            timings=RetrievalTimings(
                lexical_ms=round(lexical_ms, 3),
                vector_ms=round(vector_ms, 3),
                fusion_ms=round(fusion_ms, 3),
                rerank_ms=round(rerank_ms, 3),
                total_ms=round(total_ms, 3),
            ),
        )

    async def _validate_document_scope(
        self,
        document_ids: Sequence[UUID] | None,
        *,
        owner_id: str | None = None,
    ) -> list[UUID] | None:
        """Enforce ADR-011 document filter semantics and tenant ownership before retrieval."""
        if not document_ids:
            completed_count = (
                await self._document_repository.count_by_status(
                    DocumentStatus.COMPLETED,
                    owner_id=owner_id,
                )
                if owner_id is not None
                else await self._document_repository.count_by_status(DocumentStatus.COMPLETED)
            )
            if completed_count == 0:
                raise BadRequestError(
                    "No completed documents are available for retrieval.",
                    code=ErrorCode.NO_READY_DOCUMENTS,
                )
            return None

        unique_ids = list(dict.fromkeys(document_ids))
        docs = (
            await self._document_repository.get_by_ids(unique_ids, owner_id=owner_id)
            if owner_id is not None
            else await self._document_repository.get_by_ids(unique_ids)
        )
        docs_by_id = {doc.id: doc for doc in docs}

        missing = [str(doc_id) for doc_id in unique_ids if doc_id not in docs_by_id]
        if missing:
            raise NotFoundError(
                "One or more selected documents were not found.",
                code=ErrorCode.DOCUMENT_NOT_FOUND,
                details={"missing_document_ids": missing},
            )

        not_ready = [
            {"document_id": str(doc_id), "status": docs_by_id[doc_id].status}
            for doc_id in unique_ids
            if docs_by_id[doc_id].status != DocumentStatus.COMPLETED.value
        ]
        if not_ready:
            raise BadRequestError(
                "One or more selected documents have not completed ingestion.",
                code=ErrorCode.DOCUMENT_NOT_READY,
                details={"not_ready_documents": not_ready},
            )

        return unique_ids
