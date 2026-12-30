"""Crash-safe evaluation runner orchestrating retrieval, M8 generation, and reporting."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import UUID

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.config import Settings
from app.core.constants import DocumentStatus, EvaluationRunStatus
from app.core.exceptions import NotFoundError
from app.db.models.document import Document
from app.db.models.evaluation_run import EvaluationRun
from app.evaluation.dataset import (
    DatasetIntegrityError,
    EvalCase,
    LoadedEvalDataset,
    load_eval_dataset,
    render_fixture_pdf_bytes,
)
from app.evaluation.evaluator import FaithfulnessEvaluatorProtocol
from app.evaluation.gates import (
    QualityGateReport,
    QualityGateThresholds,
    RunComparisonReport,
    compare_evaluation_runs,
    evaluate_quality_gates,
)
from app.evaluation.metrics import (
    CaseCitationStats,
    CaseRetrievalMetrics,
    CategoryBreakdown,
    EvaluationMetricsSummary,
    RetrievalCandidate,
    aggregate_citation_metrics,
    aggregate_operational_stats,
    aggregate_retrieval_mode,
    compute_abstention_metrics,
    compute_case_citation_stats,
    compute_case_retrieval_metrics,
    compute_expected_fact_recall,
)
from app.ingestion.chunker import StructureAwareChunker
from app.ingestion.embeddings import EmbeddingProvider
from app.ingestion.pdf_parser import PyMuPDFParser
from app.llm.provider import LLMProvider
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.document_repository import DocumentRepository
from app.repositories.evaluation_repository import EvaluationRepository
from app.repositories.query_repository import QueryRepository
from app.retrieval.keyword_search import PostgresLexicalSearcher
from app.retrieval.reranker import RerankerProtocol
from app.retrieval.vector_search import PgVectorSearcher
from app.schemas.chat import ChatQueryRequest, EvidenceChunkResponse
from app.services.abstention_service import EvidenceSufficiencyEvaluator
from app.services.citation_service import CitationService
from app.services.generation_service import GenerationService
from app.services.retrieval_service import (
    LexicalSearcherProtocol,
    RetrievalService,
    VectorSearcherProtocol,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EvaluationRunExecutionResult:
    """Complete output of an evaluation execution ready for CLI or reporting."""

    run_id: UUID
    dataset_version: str
    status: EvaluationRunStatus
    metrics: EvaluationMetricsSummary
    gate_report: QualityGateReport
    comparison: RunComparisonReport | None
    reconciled_stale_run_ids: tuple[UUID, ...]
    cleaned_query_logs: int
    cleaned_documents: int


class EvaluationService:
    """Orchestrates reproducible offline/live RAG evaluations with crash-safe persistence."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        embedder: EmbeddingProvider,
        llm_provider: LLMProvider,
        settings: Settings,
        reranker: RerankerProtocol | None = None,
        faithfulness_evaluator: FaithfulnessEvaluatorProtocol | None = None,
        datasets_root: Path | None = None,
        lexical_searcher_factory: Callable[[AsyncSession], LexicalSearcherProtocol] | None = None,
        vector_searcher_factory: (
            Callable[[AsyncSession, EmbeddingProvider], VectorSearcherProtocol] | None
        ) = None,
    ) -> None:
        self._session_factory = session_factory
        self._embedder = embedder
        self._llm_provider = llm_provider
        self._settings = settings
        self._reranker = reranker
        self._faithfulness_evaluator = faithfulness_evaluator
        self._datasets_root = datasets_root
        self._lexical_searcher_factory = lexical_searcher_factory
        self._vector_searcher_factory = vector_searcher_factory

    async def run_evaluation(
        self,
        *,
        dataset_version: str | None = None,
        top_k: int | None = None,
        use_reranker: bool | None = None,
        compare_run_id: UUID | None = None,
        gate_thresholds: QualityGateThresholds | None = None,
        reconcile_stale: bool = True,
    ) -> EvaluationRunExecutionResult:
        """Execute full retrieval + M8 grounded Q&A evaluation with crash-safe tracking."""
        resolved_version = dataset_version or self._settings.eval_default_dataset_version
        resolved_top_k = top_k if top_k is not None else self._settings.retrieval_top_k
        resolved_reranker = (
            use_reranker if use_reranker is not None else self._settings.reranker_enabled
        )

        dataset = load_eval_dataset(resolved_version, base_dir=self._datasets_root)

        baseline_summary: EvaluationMetricsSummary | None = None
        if compare_run_id is not None:
            async with self._session_factory() as session:
                repo = EvaluationRepository(session)
                baseline_row = await repo.get_by_id(compare_run_id)
                if baseline_row is None:
                    raise NotFoundError(
                        f"Baseline evaluation run '{compare_run_id}' was not found."
                    )
                if not baseline_row.metrics:
                    raise DatasetIntegrityError(
                        f"Baseline evaluation run '{compare_run_id}' has no finalized metrics."
                    )
                baseline_summary = EvaluationMetricsSummary.model_validate(baseline_row.metrics)

        reconciled_ids: list[UUID] = []
        if reconcile_stale:
            async with self._session_factory() as session:
                repo = EvaluationRepository(session)
                reconciled_ids = await repo.reconcile_stale_running_runs(
                    stale_timeout_seconds=self._settings.eval_stale_timeout_seconds,
                )

        run_id = uuid.uuid4()
        run_config: dict[str, Any] = {
            "dataset_version": dataset.version,
            "dataset_sha256": dataset.manifest.dataset_sha256,
            "documents_sha256": dataset.manifest.documents_sha256,
            "top_k": resolved_top_k,
            "use_reranker": resolved_reranker,
            "provider": self._llm_provider.provider_name,
            "model": self._llm_provider.model_name,
            "embedding_model": self._settings.embedding_model_name,
            "faithfulness_enabled": (
                self._settings.eval_faithfulness_enabled
                and self._faithfulness_evaluator is not None
            ),
        }

        async with self._session_factory() as session:
            repo = EvaluationRepository(session)
            await repo.create_run(
                EvaluationRun(
                    id=run_id,
                    dataset_version=dataset.version,
                    status=EvaluationRunStatus.RUNNING.value,
                    heartbeat_at=datetime.now(UTC),
                    config=run_config,
                    metrics={},
                    sample_results=[],
                )
            )

        fixture_pdf_paths: list[Path] = []
        stop_heartbeat = asyncio.Event()
        heartbeat_task = asyncio.create_task(
            self._heartbeat_loop(run_id=run_id, stop_event=stop_heartbeat)
        )

        cleaned_qlogs = 0
        cleaned_docs = 0

        try:
            doc_uuid_by_key, created_paths = await self._ingest_fixture_documents(
                run_id=run_id,
                dataset=dataset,
            )
            fixture_pdf_paths.extend(created_paths)
            filename_to_doc_key = {spec.filename: spec.doc_key for spec in dataset.documents}
            doc_id_to_doc_key = {str(doc_uuid): key for key, doc_uuid in doc_uuid_by_key.items()}

            case_records: list[dict[str, Any]] = []
            lexical_metrics_list: list[CaseRetrievalMetrics] = []
            semantic_metrics_list: list[CaseRetrievalMetrics] = []
            hybrid_metrics_list: list[CaseRetrievalMetrics] = []
            citation_stats_list: list[CaseCitationStats] = []
            abstention_pairs: list[tuple[bool, bool]] = []
            fact_matches = 0
            fact_totals = 0
            faithfulness_scores: list[float] = []
            latencies_ms: list[int] = []
            prompt_tokens_list: list[int] = []
            completion_tokens_list: list[int] = []
            total_tokens_list: list[int] = []
            failed_cases = 0

            for case in dataset.cases:
                outcome = await self._evaluate_single_case(
                    run_id=run_id,
                    case=case,
                    top_k=resolved_top_k,
                    use_reranker=resolved_reranker,
                    doc_uuid_by_key=doc_uuid_by_key,
                    doc_id_to_doc_key=doc_id_to_doc_key,
                    filename_to_doc_key=filename_to_doc_key,
                )
                case_records.append(outcome["sample"])

                async with self._session_factory() as session:
                    repo = EvaluationRepository(session)
                    await repo.append_sample_result_and_heartbeat(run_id, outcome["sample"])

                if outcome["failed"]:
                    failed_cases += 1
                    continue

                lexical_metrics_list.append(outcome["lexical_metrics"])
                semantic_metrics_list.append(outcome["semantic_metrics"])
                hybrid_metrics_list.append(outcome["hybrid_metrics"])
                citation_stats_list.append(outcome["citation_stats"])
                abstention_pairs.append((case.expected_abstain, outcome["actual_abstain"]))
                fact_matches += outcome["fact_matched"]
                fact_totals += outcome["fact_total"]
                if outcome["faithfulness_score"] is not None:
                    faithfulness_scores.append(outcome["faithfulness_score"])
                latencies_ms.append(outcome["latency_ms"])
                prompt_tokens_list.append(outcome["prompt_tokens"])
                completion_tokens_list.append(outcome["completion_tokens"])
                total_tokens_list.append(outcome["total_tokens"])

            metrics_summary = self._assemble_summary(
                top_k=resolved_top_k,
                dataset=dataset,
                case_records=case_records,
                lexical_metrics_list=lexical_metrics_list,
                semantic_metrics_list=semantic_metrics_list,
                hybrid_metrics_list=hybrid_metrics_list,
                citation_stats_list=citation_stats_list,
                abstention_pairs=abstention_pairs,
                fact_matches=fact_matches,
                fact_totals=fact_totals,
                faithfulness_scores=faithfulness_scores,
                latencies_ms=latencies_ms,
                prompt_tokens_list=prompt_tokens_list,
                completion_tokens_list=completion_tokens_list,
                total_tokens_list=total_tokens_list,
                failed_cases=failed_cases,
            )

            gate_report = evaluate_quality_gates(metrics_summary, gate_thresholds)
            comparison = (
                compare_evaluation_runs(
                    baseline_run_id=str(compare_run_id),
                    baseline=baseline_summary,
                    current=metrics_summary,
                )
                if baseline_summary is not None and compare_run_id is not None
                else None
            )

            failure_summary = (
                f"{failed_cases} evaluation case(s) encountered execution errors."
                if failed_cases > 0
                else None
            )

            async with self._session_factory() as session:
                repo = EvaluationRepository(session)
                await repo.finalize_run(
                    run_id,
                    status=EvaluationRunStatus.COMPLETED,
                    metrics=metrics_summary.model_dump(mode="json"),
                    failure_summary=failure_summary,
                )

            cleaned_qlogs, cleaned_docs = await self._cleanup_run_artifacts(
                run_id=run_id,
                fixture_pdf_paths=fixture_pdf_paths,
            )
            fixture_pdf_paths.clear()

            return EvaluationRunExecutionResult(
                run_id=run_id,
                dataset_version=dataset.version,
                status=EvaluationRunStatus.COMPLETED,
                metrics=metrics_summary,
                gate_report=gate_report,
                comparison=comparison,
                reconciled_stale_run_ids=tuple(reconciled_ids),
                cleaned_query_logs=cleaned_qlogs,
                cleaned_documents=cleaned_docs,
            )

        except Exception as exc:
            logger.exception(
                "Evaluation run aborted due to fatal error",
                extra={"run_id": str(run_id)},
            )
            with contextlib.suppress(Exception):
                async with self._session_factory() as session:
                    repo = EvaluationRepository(session)
                    await repo.finalize_run(
                        run_id,
                        status=EvaluationRunStatus.FAILED,
                        metrics={},
                        failure_summary=f"{type(exc).__name__}: {exc}",
                    )
            raise
        finally:
            stop_heartbeat.set()
            heartbeat_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await heartbeat_task

            with contextlib.suppress(Exception):
                await self._cleanup_run_artifacts(
                    run_id=run_id,
                    fixture_pdf_paths=fixture_pdf_paths,
                )

    async def _cleanup_run_artifacts(
        self,
        *,
        run_id: UUID,
        fixture_pdf_paths: list[Path],
    ) -> tuple[int, int]:
        """Idempotently remove run-owned query_logs, fixture documents, and temp PDFs."""
        async with self._session_factory() as session:
            repo = EvaluationRepository(session)
            cleaned_qlogs, cleaned_docs = await repo.delete_run_owned_artifacts(run_id)
            if cleaned_qlogs or cleaned_docs:
                logger.info(
                    "Cleaned run-owned evaluation fixtures and query logs",
                    extra={
                        "run_id": str(run_id),
                        "cleaned_query_logs": cleaned_qlogs,
                        "cleaned_documents": cleaned_docs,
                    },
                )

        for pdf_path in fixture_pdf_paths:
            with contextlib.suppress(OSError):
                if pdf_path.exists():
                    pdf_path.unlink()
        eval_subdir = self._settings.storage_dir / f"eval_{run_id}"
        with contextlib.suppress(OSError):
            if eval_subdir.exists():
                eval_subdir.rmdir()
        return (cleaned_qlogs, cleaned_docs)

    async def _heartbeat_loop(self, *, run_id: UUID, stop_event: asyncio.Event) -> None:
        """Periodically update heartbeat_at on its own session during long-running evaluation."""
        interval = self._settings.eval_heartbeat_interval_seconds
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=interval)
                return
            except TimeoutError:
                pass

            try:
                async with self._session_factory() as session:
                    repo = EvaluationRepository(session)
                    still_active = await repo.touch_heartbeat(run_id)
                    if not still_active:
                        return
            except Exception:
                logger.warning(
                    "Evaluation heartbeat update failed",
                    extra={"run_id": str(run_id)},
                    exc_info=True,
                )

    async def _ingest_fixture_documents(
        self,
        *,
        run_id: UUID,
        dataset: LoadedEvalDataset,
    ) -> tuple[dict[str, UUID], list[Path]]:
        """Generate fixture PDFs, pre-register document UUIDs, parse, chunk, embed, and store."""
        eval_dir = self._settings.storage_dir / f"eval_{run_id}"
        eval_dir.mkdir(parents=True, exist_ok=True)

        parser = PyMuPDFParser()
        chunker = StructureAwareChunker(
            chunk_size=self._settings.chunk_size_chars,
            chunk_overlap=self._settings.chunk_overlap_chars,
        )

        doc_uuid_by_key: dict[str, UUID] = {}
        created_paths: list[Path] = []

        for spec in dataset.documents:
            doc_id = uuid.uuid4()
            pdf_bytes = render_fixture_pdf_bytes(spec)
            checksum = hashlib.sha256(pdf_bytes).hexdigest()
            pdf_path = eval_dir / f"{doc_id}_{spec.filename}"
            pdf_path.write_bytes(pdf_bytes)
            created_paths.append(pdf_path)

            # Register owned fixture document UUID BEFORE inserting into documents table.
            async with self._session_factory() as session:
                repo = EvaluationRepository(session)
                registered = await repo.register_fixture_document(run_id, doc_id)
                if not registered:
                    raise RuntimeError(
                        f"Failed to register fixture document {doc_id} on run {run_id}."
                    )

            parsed = parser.parse(pdf_path)
            chunks = chunker.chunk_document(parsed)
            embeddings = self._embedder.embed_documents([chunk.content for chunk in chunks])

            storage_key = f"eval_{run_id}/{doc_id}_{spec.filename}"
            async with self._session_factory() as session:
                doc_row = Document(
                    id=doc_id,
                    filename=spec.filename,
                    checksum=checksum,
                    storage_path=storage_key,
                    file_size=len(pdf_bytes),
                    content_type="application/pdf",
                    status=DocumentStatus.COMPLETED.value,
                    page_count=parsed.page_count,
                )
                session.add(doc_row)
                await session.flush()

                chunk_repo = ChunkRepository(
                    session=session,
                    embedding_dimension=self._settings.embedding_dimension,
                )
                await chunk_repo.replace_document_chunks(doc_id, chunks, embeddings)
                await session.commit()

            doc_uuid_by_key[spec.doc_key] = doc_id

        return doc_uuid_by_key, created_paths

    def _build_searchers(
        self,
        session: AsyncSession,
    ) -> tuple[LexicalSearcherProtocol, VectorSearcherProtocol]:
        lexical = (
            self._lexical_searcher_factory(session)
            if self._lexical_searcher_factory is not None
            else PostgresLexicalSearcher(session=session)
        )
        vector = (
            self._vector_searcher_factory(session, self._embedder)
            if self._vector_searcher_factory is not None
            else PgVectorSearcher(
                chunk_repository=ChunkRepository(
                    session=session,
                    embedding_dimension=self._settings.embedding_dimension,
                ),
                embedder=self._embedder,
            )
        )
        return lexical, vector

    async def _evaluate_single_case(
        self,
        *,
        run_id: UUID,
        case: EvalCase,
        top_k: int,
        use_reranker: bool,
        doc_uuid_by_key: dict[str, UUID],
        doc_id_to_doc_key: dict[str, str],
        filename_to_doc_key: dict[str, str],
    ) -> dict[str, Any]:
        """Evaluate retrieval modes and end-to-end M8 grounded generation for one EvalCase."""
        started = time.perf_counter()
        scoped_doc_ids = (
            [doc_uuid_by_key[key] for key in case.document_keys]
            if case.document_keys
            else list(doc_uuid_by_key.values())
        )
        qlog_id = uuid.uuid4()

        try:
            async with self._session_factory() as session:
                eval_repo = EvaluationRepository(session)
                await eval_repo.register_query_log(run_id, qlog_id)

            async with self._session_factory() as session:
                lexical_searcher, vector_searcher = self._build_searchers(session)
                doc_repo = DocumentRepository(session=session)
                chunk_repo = ChunkRepository(
                    session=session,
                    embedding_dimension=self._settings.embedding_dimension,
                )

                lexical_hits = await lexical_searcher.search(
                    case.question,
                    top_k=top_k,
                    document_ids=scoped_doc_ids,
                )
                vector_hits = await vector_searcher.search(
                    case.question,
                    top_k=top_k,
                    document_ids=scoped_doc_ids,
                )

                retrieval_service = RetrievalService(
                    document_repository=doc_repo,
                    lexical_searcher=lexical_searcher,
                    vector_searcher=vector_searcher,
                    settings=self._settings,
                    reranker=self._reranker,
                )
                generation_service = GenerationService(
                    retrieval_service=retrieval_service,
                    llm_provider=self._llm_provider,
                    query_repository=QueryRepository(session=session),
                    settings=self._settings,
                    citation_service=CitationService(
                        chunk_repository=chunk_repo,
                        document_repository=doc_repo,
                    ),
                    sufficiency_evaluator=EvidenceSufficiencyEvaluator(),
                )
                response = await generation_service.answer_question(
                    ChatQueryRequest(
                        question=case.question,
                        document_ids=scoped_doc_ids,
                        top_k=top_k,
                        use_reranker=use_reranker,
                    ),
                    request_id=f"eval-{case.case_id}",
                    query_log_id=qlog_id,
                )

            lexical_candidates = [
                RetrievalCandidate(
                    chunk_id=str(hit.chunk_id),
                    doc_key=filename_to_doc_key.get(
                        hit.filename,
                        doc_id_to_doc_key.get(str(hit.document_id), hit.filename),
                    ),
                    page_number=hit.page_number,
                    content=hit.content,
                    score=hit.score,
                    rank=hit.rank,
                )
                for hit in lexical_hits
            ]
            semantic_candidates = [
                RetrievalCandidate(
                    chunk_id=str(hit.chunk_id),
                    doc_key=filename_to_doc_key.get(
                        hit.filename,
                        doc_id_to_doc_key.get(str(hit.document_id), hit.filename),
                    ),
                    page_number=hit.page_number,
                    content=hit.content,
                    score=hit.similarity,
                    rank=hit.rank,
                )
                for hit in vector_hits
            ]
            hybrid_candidates = [
                self._to_candidate(chunk, doc_id_to_doc_key, filename_to_doc_key, rank=idx)
                for idx, chunk in enumerate(response.evidence, start=1)
            ]

            lexical_metrics = compute_case_retrieval_metrics(
                candidates=lexical_candidates,
                relevant_anchors=case.relevant_anchors,
                k=top_k,
            )
            semantic_metrics = compute_case_retrieval_metrics(
                candidates=semantic_candidates,
                relevant_anchors=case.relevant_anchors,
                k=top_k,
            )
            hybrid_metrics = compute_case_retrieval_metrics(
                candidates=hybrid_candidates,
                relevant_anchors=case.relevant_anchors,
                k=top_k,
            )

            citation_stats = compute_case_citation_stats(
                returned_citations=response.citations,
                invalid_count=response.metadata.invalid_citation_count,
                relevant_anchors=case.relevant_anchors,
                expected_abstain=case.expected_abstain,
                filename_to_doc_key=filename_to_doc_key,
            )
            fact_matched, fact_total, case_fact_recall = compute_expected_fact_recall(
                expected_facts=case.expected_facts,
                answer=response.answer,
                abstained=response.abstained,
                expected_abstain=case.expected_abstain,
            )

            faithfulness_score: float | None = None
            if (
                self._settings.eval_faithfulness_enabled
                and self._faithfulness_evaluator is not None
                and not response.abstained
            ):
                faith_res = await self._faithfulness_evaluator.evaluate(
                    question=case.question,
                    answer=response.answer,
                    evidence_texts=[c.content for c in response.evidence],
                )
                faithfulness_score = faith_res.score

            latency_ms = max(
                response.metadata.latency_ms,
                int((time.perf_counter() - started) * 1000),
            )
            sample_record: dict[str, Any] = {
                "case_id": case.case_id,
                "category": case.category,
                "subcategory": case.subcategory,
                "question": case.question,
                "status": "COMPLETED",
                "document_keys": list(case.document_keys),
                "expected_abstain": case.expected_abstain,
                "actual_abstain": response.abstained,
                "abstention_reason": response.abstention_reason,
                "answer_preview": response.answer[:1000],
                "expected_fact_recall": case_fact_recall,
                "fact_matched": fact_matched,
                "fact_total": fact_total,
                "faithfulness_score": faithfulness_score,
                "latency_ms": latency_ms,
                "token_usage": response.metadata.token_usage.model_dump(mode="json"),
                "retrieved_chunks": [
                    {
                        "rank": idx,
                        "doc_key": doc_id_to_doc_key.get(str(c.document_id), c.filename),
                        "filename": c.filename,
                        "page_number": c.page_number,
                        "chunk_index": c.chunk_index,
                        "rrf_score": c.rrf_score,
                    }
                    for idx, c in enumerate(response.evidence, start=1)
                ],
                "verified_citations": [
                    {
                        "doc_key": filename_to_doc_key.get(cit.filename, cit.filename),
                        "filename": cit.filename,
                        "page_number": cit.page_number,
                        "quoted_text": cit.quoted_text,
                    }
                    for cit in response.citations
                ],
                "relevant_anchors": [a.model_dump(mode="json") for a in case.relevant_anchors],
                "retrieval_metrics": {
                    "lexical": lexical_metrics.model_dump(mode="json"),
                    "semantic": semantic_metrics.model_dump(mode="json"),
                    "hybrid": hybrid_metrics.model_dump(mode="json"),
                },
                "citation_stats": citation_stats.model_dump(mode="json"),
            }

            return {
                "failed": False,
                "sample": sample_record,
                "lexical_metrics": lexical_metrics,
                "semantic_metrics": semantic_metrics,
                "hybrid_metrics": hybrid_metrics,
                "citation_stats": citation_stats,
                "actual_abstain": response.abstained,
                "fact_matched": fact_matched,
                "fact_total": fact_total,
                "faithfulness_score": faithfulness_score,
                "latency_ms": latency_ms,
                "prompt_tokens": response.metadata.token_usage.prompt_tokens,
                "completion_tokens": response.metadata.token_usage.completion_tokens,
                "total_tokens": response.metadata.token_usage.total_tokens,
            }
        except Exception as exc:
            logger.warning(
                "Evaluation case failed",
                extra={"run_id": str(run_id), "case_id": case.case_id, "error": str(exc)},
                exc_info=True,
            )
            return {
                "failed": True,
                "sample": {
                    "case_id": case.case_id,
                    "category": case.category,
                    "subcategory": case.subcategory,
                    "question": case.question,
                    "status": "FAILED",
                    "error": f"{type(exc).__name__}: {exc}",
                    "document_keys": list(case.document_keys),
                    "expected_abstain": case.expected_abstain,
                    "relevant_anchors": [a.model_dump(mode="json") for a in case.relevant_anchors],
                },
            }

    @staticmethod
    def _to_candidate(
        chunk: EvidenceChunkResponse,
        doc_id_to_doc_key: dict[str, str],
        filename_to_doc_key: dict[str, str],
        *,
        rank: int,
    ) -> RetrievalCandidate:
        doc_key = filename_to_doc_key.get(
            chunk.filename,
            doc_id_to_doc_key.get(str(chunk.document_id), chunk.filename),
        )
        return RetrievalCandidate(
            chunk_id=str(chunk.chunk_id),
            doc_key=doc_key,
            page_number=chunk.page_number,
            content=chunk.content,
            score=chunk.rrf_score,
            rank=rank,
        )

    @staticmethod
    def _assemble_summary(
        *,
        top_k: int,
        dataset: LoadedEvalDataset,
        case_records: list[dict[str, Any]],
        lexical_metrics_list: list[CaseRetrievalMetrics],
        semantic_metrics_list: list[CaseRetrievalMetrics],
        hybrid_metrics_list: list[CaseRetrievalMetrics],
        citation_stats_list: list[CaseCitationStats],
        abstention_pairs: list[tuple[bool, bool]],
        fact_matches: int,
        fact_totals: int,
        faithfulness_scores: list[float],
        latencies_ms: list[int],
        prompt_tokens_list: list[int],
        completion_tokens_list: list[int],
        total_tokens_list: list[int],
        failed_cases: int,
    ) -> EvaluationMetricsSummary:
        """Assemble global and per-category metric rollups."""
        expected_fact_recall = round(fact_matches / fact_totals, 6) if fact_totals > 0 else None
        faithfulness_avg = (
            round(sum(faithfulness_scores) / len(faithfulness_scores), 6)
            if faithfulness_scores
            else None
        )

        by_category: dict[str, CategoryBreakdown] = {}
        categories = sorted({c.category for c in dataset.cases})
        for category in categories:
            cat_cases = [c for c in dataset.cases if c.category == category]
            cat_samples = [s for s in case_records if s["category"] == category]
            cat_completed = [s for s in cat_samples if s["status"] == "COMPLETED"]
            cat_failed = len(cat_samples) - len(cat_completed)

            cat_hybrid = [
                CaseRetrievalMetrics.model_validate(s["retrieval_metrics"]["hybrid"])
                for s in cat_completed
            ]
            cat_citations = [
                CaseCitationStats.model_validate(s["citation_stats"]) for s in cat_completed
            ]
            cat_abstain = [
                (bool(s["expected_abstain"]), bool(s["actual_abstain"])) for s in cat_completed
            ]

            cat_fact_matches = 0
            cat_fact_totals = 0
            cat_faith_scores: list[float] = []
            for s in cat_completed:
                cat_fact_matches += int(s.get("fact_matched", 0))
                cat_fact_totals += int(s.get("fact_total", 0))
                if s.get("faithfulness_score") is not None:
                    cat_faith_scores.append(float(s["faithfulness_score"]))

            by_category[category] = CategoryBreakdown(
                category=category,
                total_cases=len(cat_cases),
                completed_cases=len(cat_completed),
                failed_cases=cat_failed,
                hybrid_retrieval=aggregate_retrieval_mode(cat_hybrid, k=top_k),
                citations=aggregate_citation_metrics(cat_citations),
                abstention=compute_abstention_metrics(cat_abstain),
                expected_fact_recall=(
                    round(cat_fact_matches / cat_fact_totals, 6) if cat_fact_totals > 0 else None
                ),
                faithfulness_score=(
                    round(sum(cat_faith_scores) / len(cat_faith_scores), 6)
                    if cat_faith_scores
                    else None
                ),
            )

        return EvaluationMetricsSummary(
            top_k=top_k,
            total_cases=len(dataset.cases),
            completed_cases=len(dataset.cases) - failed_cases,
            failed_cases=failed_cases,
            lexical_retrieval=aggregate_retrieval_mode(lexical_metrics_list, k=top_k),
            semantic_retrieval=aggregate_retrieval_mode(semantic_metrics_list, k=top_k),
            hybrid_retrieval=aggregate_retrieval_mode(hybrid_metrics_list, k=top_k),
            citations=aggregate_citation_metrics(citation_stats_list),
            abstention=compute_abstention_metrics(abstention_pairs),
            expected_fact_recall=expected_fact_recall,
            faithfulness_score=faithfulness_avg,
            operational=aggregate_operational_stats(
                latencies_ms=latencies_ms,
                prompt_tokens=prompt_tokens_list,
                completion_tokens=completion_tokens_list,
                total_tokens=total_tokens_list,
                failed_cases=failed_cases,
            ),
            by_category=by_category,
        )
