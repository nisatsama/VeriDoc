"""Grounded answer generation service with citation verification and abstention."""

import inspect
import logging
import time
import uuid
from typing import Any, Protocol

from app.core.config import Settings
from app.core.constants import AnswerStatus, QueryLogStatus
from app.core.exceptions import VeriDocError
from app.core.metrics import metrics
from app.db.models.query_log import QueryLog
from app.llm.context import select_and_order_context_chunks, trim_history_to_budget
from app.llm.output_parser import StructuredLLMOutput, parse_llm_json_output
from app.llm.prompts import build_grounded_prompt
from app.llm.provider import LLMProvider, LLMRequest, TokenUsage
from app.repositories.query_repository import QueryRepository
from app.retrieval.models import RetrievalFilters, RetrievedChunk
from app.schemas.chat import (
    ChatQueryRequest,
    ChatQueryResponse,
    EvidenceChunkResponse,
    EvidenceReferenceResponse,
    GenerationMetadataResponse,
    VerifiedCitationResponse,
)
from app.services.abstention_service import (
    ABSTENTION_FALLBACK_ANSWER,
    EvidenceSufficiencyEvaluator,
)
from app.services.citation_service import (
    CitationService,
    VerifiedCitation,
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
    """Orchestrates retrieval, LLM generation, citation verification, abstention, and logging."""

    def __init__(
        self,
        *,
        retrieval_service: RetrievalServiceProtocol,
        llm_provider: LLMProvider,
        query_repository: QueryRepository,
        settings: Settings,
        citation_service: CitationService | None = None,
        sufficiency_evaluator: EvidenceSufficiencyEvaluator | None = None,
    ) -> None:
        self._retrieval_service = retrieval_service
        self._llm_provider = llm_provider
        self._query_repository = query_repository
        self._settings = settings
        if citation_service is None:
            raise ValueError("GenerationService requires an explicitly configured CitationService.")
        self._citation_service = citation_service
        self._sufficiency_evaluator = sufficiency_evaluator or EvidenceSufficiencyEvaluator()

    async def answer_question(
        self,
        request: ChatQueryRequest,
        *,
        request_id: str | None = None,
        query_log_id: uuid.UUID | None = None,
        owner_id: str | None = None,
    ) -> ChatQueryResponse:
        """Retrieve evidence, budget context, generate, verify citations, abstain, and log."""
        started = time.perf_counter()
        resolved_request_id = (request_id or uuid.uuid4().hex)[:64]

        raw_history = await self._load_conversation_history(
            request.conversation_id,
            owner_id=owner_id,
        )
        trimmed_history = trim_history_to_budget(
            raw_history,
            max_turns=self._settings.rag_max_history_turns,
            token_budget=self._settings.rag_history_token_budget,
        )

        filters = RetrievalFilters.from_sequences(
            categories=request.categories,
            source_formats=request.source_formats,
            languages=request.languages,
            section_query=request.section_query,
        )
        retrieve_kwargs: dict[str, Any] = {
            "document_ids": request.document_ids,
            "top_k": request.top_k,
            "use_reranker": request.use_reranker,
        }
        if request.retrieval_mode is not None and _accepts_kwarg(
            self._retrieval_service.retrieve, "mode"
        ):
            retrieve_kwargs["mode"] = request.retrieval_mode
        if not filters.is_empty and _accepts_kwarg(self._retrieval_service.retrieve, "filters"):
            retrieve_kwargs["filters"] = filters
        if owner_id is not None and _accepts_kwarg(self._retrieval_service.retrieve, "owner_id"):
            retrieve_kwargs["owner_id"] = owner_id

        retrieval_result = await self._retrieval_service.retrieve(
            request.question,
            **retrieve_kwargs,
        )

        context_selection = select_and_order_context_chunks(
            retrieval_result.chunks,
            token_budget=self._settings.rag_context_token_budget,
        )
        selected_chunks = list(context_selection.selected_chunks)

        scoped_doc_ids = [str(doc_id) for doc_id in (request.document_ids or [])]
        retrieved_chunk_ids = [str(chunk.chunk_id) for chunk in selected_chunks]

        if not selected_chunks:
            empty_report = await self._citation_service.verify_citations(
                (),
                retrieved_chunks=(),
                scoped_document_ids=request.document_ids,
            )
            empty_decision = self._sufficiency_evaluator.evaluate(
                question=request.question,
                retrieved_chunks=(),
                llm_output=None,
                verification_report=empty_report,
            )
            latency_ms = max(0, int((time.perf_counter() - started) * 1000))
            empty_answer = (
                "Insufficient evidence: no matching document passages were retrieved "
                "to answer this question."
            )
            empty_explanation = (
                empty_decision.reason
                or "Hybrid retrieval returned zero relevant passages for the query."
            )
            token_usage = TokenUsage(
                prompt_tokens=0,
                completion_tokens=0,
                total_tokens=0,
                model=self._llm_provider.model_name,
            )
            query_log = await self._persist_query_log(
                query_log_id=query_log_id,
                request_id=resolved_request_id,
                owner_id=owner_id,
                conversation_id=request.conversation_id,
                question=request.question,
                document_ids=scoped_doc_ids,
                retrieved_chunk_ids=retrieved_chunk_ids,
                answer=empty_answer,
                abstained=True,
                citations=[],
                invalid_citation_count=0,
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
                conversation_id=request.conversation_id,
                question=request.question,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer=empty_answer,
                sufficiency_explanation=empty_explanation,
                abstained=True,
                abstention_reason=empty_decision.reason,
                verified_citations=[],
                invalid_citation_count=0,
                provider=self._llm_provider.provider_name,
                model=self._llm_provider.model_name,
                latency_ms=latency_ms,
                token_usage=token_usage,
                retrieval_result=retrieval_result,
                evidence_chunks=selected_chunks,
                context_tokens_used=context_selection.used_tokens,
                context_chunks_dropped=len(context_selection.dropped_chunks),
                history_turns_used=len(trimmed_history),
            )

        built_prompt = build_grounded_prompt(
            question=request.question,
            chunks=selected_chunks,
            history=trimmed_history,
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
            metrics.inc(
                "veridoc_llm_requests_total",
                labels={"provider": provider_name, "status": "failed"},
                help_text="Total LLM generation requests by provider and outcome.",
            )
            await self._record_failed_query_log_safely(
                query_log_id=query_log_id,
                request_id=resolved_request_id,
                owner_id=owner_id,
                conversation_id=request.conversation_id,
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

        verification_report = await self._citation_service.verify_citations(
            parsed.output.evidence_references,
            retrieved_chunks=selected_chunks,
            scoped_document_ids=request.document_ids,
        )
        decision = self._sufficiency_evaluator.evaluate(
            question=request.question,
            retrieved_chunks=selected_chunks,
            llm_output=parsed.output,
            verification_report=verification_report,
        )

        if decision.abstained:
            final_citations: list[VerifiedCitation] = []
            abstention_reason = decision.reason or parsed.output.sufficiency_explanation
            if parsed.output.status == AnswerStatus.INSUFFICIENT_EVIDENCE:
                final_answer = parsed.output.answer
            else:
                final_answer = (
                    f"Insufficient evidence: {abstention_reason}"
                    if abstention_reason
                    else ABSTENTION_FALLBACK_ANSWER
                )
            final_explanation = abstention_reason
            log_status = QueryLogStatus.INSUFFICIENT_EVIDENCE
        else:
            final_citations = list(verification_report.verified_citations)
            abstention_reason = None
            final_answer = parsed.output.answer
            final_explanation = parsed.output.sufficiency_explanation
            log_status = QueryLogStatus.SUCCEEDED

        citations_log_payload = [
            VerifiedCitationResponse(
                document_id=cit.document_id,
                filename=cit.filename,
                chunk_id=cit.chunk_id,
                page_number=cit.page_number,
                quoted_text=cit.quoted_text,
            ).model_dump(mode="json")
            for cit in final_citations
        ]

        latency_ms = max(0, int((time.perf_counter() - started) * 1000))
        metrics.inc(
            "veridoc_llm_requests_total",
            labels={"provider": parsed.provider, "status": log_status.value.lower()},
            help_text="Total LLM generation requests by provider and outcome.",
        )
        metrics.observe(
            "veridoc_llm_duration_seconds",
            latency_ms / 1000.0,
            labels={"provider": parsed.provider},
            help_text="End-to-end grounded generation latency in seconds.",
        )
        if token_usage is not None:
            if token_usage.prompt_tokens:
                metrics.inc(
                    "veridoc_llm_tokens_total",
                    labels={"provider": parsed.provider, "kind": "prompt"},
                    amount=float(token_usage.prompt_tokens),
                    help_text="Total LLM tokens consumed by provider and kind.",
                )
            if token_usage.completion_tokens:
                metrics.inc(
                    "veridoc_llm_tokens_total",
                    labels={"provider": parsed.provider, "kind": "completion"},
                    amount=float(token_usage.completion_tokens),
                    help_text="Total LLM tokens consumed by provider and kind.",
                )
        query_log = await self._persist_query_log(
            query_log_id=query_log_id,
            request_id=resolved_request_id,
            owner_id=owner_id,
            conversation_id=request.conversation_id,
            question=request.question,
            document_ids=scoped_doc_ids,
            retrieved_chunk_ids=retrieved_chunk_ids,
            answer=final_answer,
            abstained=decision.abstained,
            citations=citations_log_payload,
            invalid_citation_count=verification_report.invalid_count,
            provider=parsed.provider,
            model=parsed.model,
            status=log_status,
            error_code=None,
            latency_ms=latency_ms,
            token_usage=token_usage,
        )

        logger.info(
            "Completed grounded answer verification",
            extra={
                "request_id": resolved_request_id,
                "query_id": str(query_log.id),
                "conversation_id": request.conversation_id,
                "provider": parsed.provider,
                "model": parsed.model,
                "status": decision.status.value,
                "abstained": decision.abstained,
                "triggered_rules": [rule.value for rule in decision.triggered_rules],
                "retrieved_chunk_count": len(selected_chunks),
                "context_chunks_dropped": len(context_selection.dropped_chunks),
                "context_tokens_used": context_selection.used_tokens,
                "history_turns_used": len(trimmed_history),
                "verified_citation_count": len(final_citations),
                "invalid_citation_count": verification_report.invalid_count,
                "latency_ms": latency_ms,
                "prompt_tokens": token_usage.prompt_tokens if token_usage else None,
                "completion_tokens": token_usage.completion_tokens if token_usage else None,
                "total_tokens": token_usage.total_tokens if token_usage else None,
            },
        )

        return self._build_response(
            query_log_id=query_log.id,
            request_id=resolved_request_id,
            conversation_id=request.conversation_id,
            question=request.question,
            status=decision.status,
            answer=final_answer,
            sufficiency_explanation=final_explanation,
            abstained=decision.abstained,
            abstention_reason=abstention_reason,
            verified_citations=final_citations,
            invalid_citation_count=verification_report.invalid_count,
            provider=parsed.provider,
            model=parsed.model,
            latency_ms=latency_ms,
            token_usage=token_usage or TokenUsage(model=parsed.model),
            retrieval_result=retrieval_result,
            evidence_chunks=selected_chunks,
            context_tokens_used=context_selection.used_tokens,
            context_chunks_dropped=len(context_selection.dropped_chunks),
            history_turns_used=len(trimmed_history),
            supporting_facts=parsed.output.supporting_facts or [],
            contradictions_noted=parsed.output.contradictions_noted or [],
        )

    async def _load_conversation_history(
        self,
        conversation_id: str | None,
        *,
        owner_id: str | None = None,
    ) -> list[tuple[str, str]]:
        """Load bounded prior Q&A turns safely when conversation_id is supplied."""
        if not conversation_id or self._settings.rag_max_history_turns <= 0:
            return []
        loader = getattr(self._query_repository, "list_by_conversation", None)
        if not callable(loader):
            return []
        if owner_id is not None and _accepts_kwarg(loader, "owner_id"):
            rows = await loader(
                conversation_id,
                owner_id=owner_id,
                limit=self._settings.rag_max_history_turns,
            )
        else:
            rows = await loader(conversation_id, limit=self._settings.rag_max_history_turns)
        return [(row.question, row.answer) for row in rows if row.question and row.answer]

    async def _persist_query_log(
        self,
        *,
        query_log_id: uuid.UUID | None = None,
        request_id: str,
        owner_id: str | None = None,
        conversation_id: str | None = None,
        question: str,
        document_ids: list[str],
        retrieved_chunk_ids: list[str],
        answer: str,
        abstained: bool,
        citations: list[dict[str, Any]],
        invalid_citation_count: int,
        provider: str,
        model: str,
        status: QueryLogStatus,
        error_code: str | None,
        latency_ms: int,
        token_usage: TokenUsage | None,
    ) -> QueryLog:
        """Persist a QueryLog row and roll back cleanly if persistence fails."""
        record = QueryLog(
            id=query_log_id or uuid.uuid4(),
            request_id=request_id,
            owner_id=owner_id,
            conversation_id=conversation_id,
            question=question,
            document_ids=document_ids,
            retrieved_chunk_ids=retrieved_chunk_ids,
            answer=answer,
            abstained=abstained,
            citations=citations,
            invalid_citation_count=invalid_citation_count,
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
        query_log_id: uuid.UUID | None = None,
        request_id: str,
        owner_id: str | None = None,
        conversation_id: str | None = None,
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
                query_log_id=query_log_id,
                request_id=request_id,
                owner_id=owner_id,
                conversation_id=conversation_id,
                question=question,
                document_ids=document_ids,
                retrieved_chunk_ids=retrieved_chunk_ids,
                answer="",
                abstained=True,
                citations=[],
                invalid_citation_count=0,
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
        conversation_id: str | None = None,
        question: str,
        status: AnswerStatus,
        answer: str,
        sufficiency_explanation: str,
        abstained: bool,
        abstention_reason: str | None,
        verified_citations: list[VerifiedCitation],
        invalid_citation_count: int,
        provider: str,
        model: str,
        latency_ms: int,
        token_usage: TokenUsage,
        retrieval_result: RetrievalResult,
        evidence_chunks: list[RetrievedChunk] | None = None,
        context_tokens_used: int | None = None,
        context_chunks_dropped: int = 0,
        history_turns_used: int = 0,
        supporting_facts: list[str] | None = None,
        contradictions_noted: list[str] | None = None,
    ) -> ChatQueryResponse:
        verified_payload = [
            VerifiedCitationResponse(
                document_id=cit.document_id,
                filename=cit.filename,
                chunk_id=cit.chunk_id,
                page_number=cit.page_number,
                quoted_text=cit.quoted_text,
            )
            for cit in verified_citations
        ]
        reference_payload = [
            EvidenceReferenceResponse(
                document_id=cit.document_id,
                chunk_id=cit.chunk_id,
                filename=cit.filename,
                page_number=cit.page_number,
                quoted_text=cit.quoted_text,
            )
            for cit in verified_citations
        ]
        chunks_to_return = (
            evidence_chunks if evidence_chunks is not None else retrieval_result.chunks
        )
        return ChatQueryResponse(
            query_id=query_log_id,
            question=question,
            status=status,
            answer=answer,
            sufficiency_explanation=sufficiency_explanation,
            abstained=abstained,
            abstention_reason=abstention_reason,
            citations=verified_payload,
            evidence_references=reference_payload,
            evidence=[self._to_evidence_chunk(chunk) for chunk in chunks_to_return],
            metadata=GenerationMetadataResponse(
                request_id=request_id,
                provider=provider,
                model=model,
                latency_ms=latency_ms,
                invalid_citation_count=invalid_citation_count,
                token_usage=token_usage,
                lexical_hit_count=retrieval_result.lexical_hit_count,
                vector_hit_count=retrieval_result.vector_hit_count,
                reranked=retrieval_result.reranked,
                conversation_id=conversation_id,
                context_tokens_used=context_tokens_used,
                context_chunks_dropped=context_chunks_dropped,
                history_turns_used=history_turns_used,
                supporting_facts=supporting_facts or [],
                contradictions_noted=contradictions_noted or [],
            ),
        )


def _accepts_kwarg(fn: Any, kwarg_name: str) -> bool:
    """Avoid forwarding optional Phase 3/4 kwargs to legacy test stub signatures."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    return kwarg_name in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    )
