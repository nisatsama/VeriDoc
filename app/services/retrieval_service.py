"""Hybrid retrieval orchestration service combining FTS, pgvector, and RRF."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import UUID

from app.core.config import Settings
from app.core.constants import DocumentStatus, ErrorCode
from app.core.exceptions import BadRequestError, NotFoundError
from app.repositories.document_repository import DocumentRepository
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.models import LexicalSearchHit, RetrievedChunk, VectorSearchHit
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


class RetrievalService:
    """Validates document scope and orchestrates hybrid retrieval with RRF."""

    def __init__(
        self,
        *,
        document_repository: DocumentRepository,
        lexical_searcher: LexicalSearcherProtocol,
        vector_searcher: VectorSearcherProtocol,
        settings: Settings,
        reranker: RerankerProtocol | None = None,
    ) -> None:
        self._document_repository = document_repository
        self._lexical_searcher = lexical_searcher
        self._vector_searcher = vector_searcher
        self._settings = settings
        self._reranker = reranker

    async def retrieve(
        self,
        query: str,
        *,
        document_ids: Sequence[UUID] | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        use_reranker: bool = False,
    ) -> RetrievalResult:
        """Validate query and document scope, run FTS + pgvector, and fuse with RRF."""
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

        if use_reranker and self._reranker is None:
            raise BadRequestError(
                "Reranking was requested, but the reranker is disabled on this server.",
                code=ErrorCode.RERANKER_DISABLED,
            )

        scoped_ids = await self._validate_document_scope(document_ids)

        lexical_hits = await self._lexical_searcher.search(
            cleaned_query,
            top_k=resolved_candidate_k,
            document_ids=scoped_ids,
            only_completed_documents=True,
        )
        vector_hits = await self._vector_searcher.search(
            cleaned_query,
            top_k=resolved_candidate_k,
            document_ids=scoped_ids,
            only_completed_documents=True,
        )

        fused = reciprocal_rank_fusion(
            lexical_hits,
            vector_hits,
            rrf_k=self._settings.retrieval_rrf_k,
            top_k=resolved_candidate_k if (use_reranker and self._reranker) else resolved_top_k,
        )

        reranked = False
        if use_reranker and self._reranker is not None and fused:
            fused = self._reranker.rerank(cleaned_query, fused, top_k=resolved_top_k)
            reranked = True
        else:
            fused = fused[:resolved_top_k]

        return RetrievalResult(
            query=cleaned_query,
            chunks=fused,
            lexical_hit_count=len(lexical_hits),
            vector_hit_count=len(vector_hits),
            reranked=reranked,
        )

    async def _validate_document_scope(
        self,
        document_ids: Sequence[UUID] | None,
    ) -> list[UUID] | None:
        """Enforce ADR-011 document filter semantics before running retrieval."""
        if not document_ids:
            completed_count = await self._document_repository.count_by_status(
                DocumentStatus.COMPLETED
            )
            if completed_count == 0:
                raise BadRequestError(
                    "No completed documents are available for retrieval.",
                    code=ErrorCode.NO_READY_DOCUMENTS,
                )
            return None

        unique_ids = list(dict.fromkeys(document_ids))
        docs = await self._document_repository.get_by_ids(unique_ids)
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
