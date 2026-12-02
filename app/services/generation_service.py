"""Grounded answer generation service coordinating retrieval, LLM calls, and query logs."""

import logging
import time
import uuid
from typing import Protocol

from app.core.config import Settings
from app.core.constants import AnswerStatus, QueryLogStatus
from app.core.exceptions import VeriDocError
from app.db.models.query_log import QueryLog
from app.llm.output_parser import StructuredLLMOutput, parse_llm_json_output
from app.llm.prompts import build_grounded_prompt
from app.llm.provider import LLMProvider, LLMRequest, TokenUsage
from app.repositories.query_repository import QueryRepository
from app.retrieval.models import RetrievedChunk
from app.schemas.chat import (
    ChatQueryRequest,
    ChatQueryResponse,
    EvidenceChunkResponse,
    EvidenceReferenceResponse,
    GenerationMetadataResponse,
)
from app.services.retrieval_service import RetrievalResult

logger = logging.getLogger(__name__)


class RetrievalServiceProtocol(Protocol):
    """Structural interface expected from RetrievalService."""

    async def retrieve(
        self,
        query: str,
        *,
        document_ids: list[uuid.UUID] | None = None,
        top_k: int | None = None,
        candidate_k: int | None = None,
        use_reranker: bool = False,
    ) -> RetrievalResult:
        """Retrieve ranked evidence chunks for the user query."""


class GenerationService:
    """Orchestrates hybrid retrieval, grounded prompting, LLM validation, and logging."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalServiceProtocol,
        llm_provider: LLMProvider,
        query_repository: QueryRepository,
        settings: Settings,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._llm_provider = llm_provider
        self._query_repository = query_repository
        self._settings = settings

    async def answer_question(
        self,
        request: ChatQueryRequest,
        *,
        request_id: str | None = None,
    ) -> ChatQueryResponse:
        """Retrieve relevant evidence, generate grounded JSON output, and log telemetry."""
        started = time.perf_counter()
        resolved_request_id = (request_id or uuid.uuid4().hex)[:64]

        retrieval_result = await self._retrieval_service.retrieve(
            request.question,
            document_ids=request.document_ids,
            top_k=request.top_k,
            use_reranker=request.use_reranker,
        )

        scoped_doc_ids = [str(doc_id) for doc_id in (request.document_ids or [])]
        retrieved_chunk_ids = [str(chunk.chunk_id) for chunk in retrieval_result.chunks]

        if not retrieval_result.chunks:
            latency_ms = max(0, int((time.perf_counter() - started) * 1000))
            empty_output = StructuredLLMOutput(
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=(
                    "Insufficient evidence: no matching document passages were retrieved "
                    "to answer this question."
                ),
                evidence_references=[],
                sufficiency_explanation=(
                    "Hybrid retrieval returned zero relevant passages for the query."
                ),
            )
            token_usage = TokenUsage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                model=self._llm_provider.model_name,
            )
            query_log = await self._persist_query_log(
                request_id=resolved_request_id,
                question=request.question,
                document_ids=scoped_doc_ids,
                retrieved_chunk_ids=retrieved_chunk_ids,
                output=empty_output,
                provider=self._llm_provider.provider_name,
                model=self._llm_provider.model_name,
                status=QueryLogStatus.INSUFFICIENT_EVIDENCE,
                error_code=None,
                latency_ms=latency_ms,
                token_usage=token_usage,
            )
            return self._build_response(
                query_log_id=query_log.id,
                request_id=resolved_request_id,
                question=request.question,
                output=empty_output,
                provider=self._llm_provider.provider_name,
                model=self._llm_provider.model_name,
                latency_ms=latency_ms,
                token_usage=token_usage,
                retrieval_result=retrieval_result,
            )

        built_prompt = build_grounded_prompt(
            question=request.question,
            chunks=retrieval_result.chunks,
        )
        llm_request = LLMRequest(
            system_instruction=built_prompt.system_instruction,
            user_prompt=built_prompt.user_prompt,
            temperature=self._settings.llm_temperature,
            max_output_tokens=self._settings.llm_max_output_tokens,
            timeout_seconds=self._settings.llm_timeout_seconds,
            response_schema=StructuredLLMOutput,
            request_id=resolved_request_id,
        )

        token_usage: TokenUsage | None = None
        provider_name = self._llm_provider.provider_name
        model_name = self._llm_provider.model_name

        try:
            llm_response = await self._llm_provider.generate(llm_request)
            provider_name = llm_response.provider
            model_name = llm_response.model
            token_usage = llm_response.token_usage
            parsed = parse_llm_json_output(
                llm_response.raw_text,
                provider=provider_name,
                model=model_name,
            )
        except VeriDocError as exc:
            latency_ms = max(0, int((time.perf_counter() - started) * 1000))
            await self._record_failed_query_log_safely(
                request_id=resolved_request_id,
                question=request.question,
                document_ids=scoped_doc_ids,
                retrieved_chunk_ids=retrieved_chunk_ids,
                provider=provider_name,
                model=model_name,
                error_code=exc.code,
                latency_ms=latency_ms,
                token_usage=token_usage,
            )
            raise

        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
        log_status = (
            QueryLogStatus.INSUFFICIENT_EVIDENCE
            if parsed.output.status == AnswerStatus.INSUFFICIENT_EVIDENCE
            else QueryLogStatus.SUCCEEDED
        )
        query_log = await self._persist_query_log(
            request_id=resolved_request_id,
            question=request.question,
            document_ids=scoped_doc_ids,
            retrieved_chunk_ids=retrieved_chunk_ids,
            output=parsed.output,
            provider=parsed.provider,
            model=parsed.model,
            status=log_status,
            error_code=None,
            latency_ms=latency_ms,
            token_usage=token_usage,
        )

        logger.info(
            "Completed grounded answer generation",
            extra={
                "request_id": resolved_request_id,
                "query_id": str(query_log.id),
                "provider": parsed.provider,
                "model": parsed.model,
                "status": parsed.output.status.value,
                "retrieved_chunk_count": len(retrieval_result.chunks),
                "evidence_reference_count": len(parsed.output.evidence_references),
                "latency_ms": latency_ms,
                "prompt_tokens": token_usage.prompt_tokens if token_usage else None,
                "completion_tokens": token_usage.completion_tokens if token_usage else None,
                "total_tokens": token_usage.total_tokens if token_usage else None,
            },
        )

        return self._build_response(
            query_log_id=query_log.id,
            request_id=resolved_request_id,
            question=request.question,
            output=parsed.output,
            provider=parsed.provider,
            model=parsed.model,
            latency_ms=latency_ms,
            token_usage=token_usage or TokenUsage(model=parsed.model),
            retrieval_result=retrieval_result,
        )

    async def _persist_query_log(
        self,
        *,
        request_id: str,
        question: str,
        document_ids: list[str],
        retrieved_chunk_ids: list[str],
        output: StructuredLLMOutput | None,
        provider: str,
        model: str,
        status: QueryLogStatus,
        error_code: str | None,
        latency_ms: int,
        token_usage: TokenUsage | None,
    ) -> QueryLog:
        """Persist a QueryLog row and roll back cleanly if persistence fails."""
        references_payload = (
            [ref.model_dump(mode="json") for ref in output.evidence_references]
            if output is not None
            else []
        )
        abstained = (
            output.status == AnswerStatus.INSUFFICIENT_EVIDENCE if output is not None else True
        )
        record = QueryLog(
            request_id=request_id,
            question=question,
            document_ids=document_ids,
            retrieved_chunk_ids=retrieved_chunk_ids,
            answer=output.answer if output is not None else "",
            abstained=abstained,
            citations=references_payload,
            invalid_citation_count=0,
            provider=provider,
            model=model,
            status=status.value,
            error_code=error_code,
            latency_ms=latency_ms,
            token_usage=token_usage.model_dump() if token_usage is not None else None,
        )
        try:
            return await self._query_repository.create(record)
        except Exception:
            await self._query_repository.rollback()
            logger.exception(
                "Failed to persist query log entry",
                extra={
                    "request_id": request_id,
                    "provider": provider,
                    "model": model,
                    "status": status.value,
                },
            )
            raise

    async def _record_failed_query_log_safely(
        self,
        *,
        request_id: str,
        question: str,
        document_ids: list[str],
        retrieved_chunk_ids: list[str],
        provider: str,
        model: str,
        error_code: str,
        latency_ms: int,
        token_usage: TokenUsage | None,
    ) -> None:
        """Best-effort telemetry logging on provider/output failures without masking root cause."""
        logger.warning(
            "Grounded answer generation failed",
            extra={
                "request_id": request_id,
                "provider": provider,
                "model": model,
                "error_code": error_code,
                "retrieved_chunk_count": len(retrieved_chunk_ids),
                "latency_ms": latency_ms,
            },
        )
        try:
            await self._persist_query_log(
                request_id=request_id,
                question=question,
                document_ids=document_ids,
                retrieved_chunk_ids=retrieved_chunk_ids,
                output=None,
                provider=provider,
                model=model,
                status=QueryLogStatus.FAILED,
                error_code=error_code,
                latency_ms=latency_ms,
                token_usage=token_usage,
            )
        except Exception:
            # Original LLM error must still surface to caller.
            return

    @staticmethod
    def _to_evidence_chunk(chunk: RetrievedChunk) -> EvidenceChunkResponse:
        return EvidenceChunkResponse(
            chunk_id=chunk.chunk_id,
            document_id=chunk.document_id,
            filename=chunk.filename,
            page_number=chunk.page_number,
            chunk_index=chunk.chunk_index,
            content=chunk.content,
            rrf_score=round(chunk.rrf_score, 6),
        )

    def _build_response(
        self,
        *,
        query_log_id: uuid.UUID,
        request_id: str,
        question: str,
        output: StructuredLLMOutput,
        provider: str,
        model: str,
        latency_ms: int,
        token_usage: TokenUsage,
        retrieval_result: RetrievalResult,
    ) -> ChatQueryResponse:
        return ChatQueryResponse(
            query_id=query_log_id,
            question=question,
            status=output.status,
            answer=output.answer,
            sufficiency_explanation=output.sufficiency_explanation,
            abstained=output.status == AnswerStatus.INSUFFICIENT_EVIDENCE,
            evidence_references=[
                EvidenceReferenceResponse(
                    document_id=ref.document_id,
                    chunk_id=ref.chunk_id,
                    quoted_text=ref.quoted_text,
                )
                for ref in output.evidence_references
            ],
            evidence=[self._to_evidence_chunk(chunk) for chunk in retrieval_result.chunks],
            metadata=GenerationMetadataResponse(
                request_id=request_id,
                provider=provider,
                model=model,
                latency_ms=latency_ms,
                token_usage=token_usage,
                lexical_hit_count=retrieval_result.lexical_hit_count,
                vector_hit_count=retrieval_result.vector_hit_count,
                reranked=retrieval_result.reranked,
            ),
        )
