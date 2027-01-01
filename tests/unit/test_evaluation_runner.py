"""Unit tests for prompt-only mock adapter, anti-leakage, CLI guards, and read-only routes."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from uuid import uuid4

import pytest
from app.core.constants import AnswerStatus, EvaluationRunStatus
from app.evaluation.cli import main as cli_main
from app.evaluation.cli import parse_args, run_cli_async
from app.evaluation.dataset import (
    load_eval_dataset,
    normalize_eval_text,
    render_fixture_pdf_bytes,
)
from app.evaluation.mock_adapter import eval_prompt_mock_builder
from app.ingestion.chunker import StructureAwareChunker
from app.ingestion.pdf_parser import PyMuPDFParser
from app.llm.prompts import build_grounded_prompt
from app.llm.provider import LLMRequest
from app.main import create_app
from app.retrieval.models import RetrievedChunk
from app.services.abstention_service import EvidenceSufficiencyEvaluator
from app.services.citation_service import CitationVerificationReport, VerifiedCitation


@pytest.mark.unit
def test_cli_refuses_live_gemini_without_confirm_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    """CLI exits non-zero before DB/network calls when --provider gemini lacks confirmation."""
    called = False

    def _fail_if_called(*args: object, **kwargs: object) -> object:
        nonlocal called
        called = True
        raise AssertionError("DB engine must not be initialized without --confirm-live-llm")

    monkeypatch.setattr("app.evaluation.cli.create_async_engine_from_settings", _fail_if_called)

    exit_code = cli_main(["--provider", "gemini"])
    assert exit_code == 1
    assert called is False


@pytest.mark.unit
@pytest.mark.asyncio
async def test_cli_run_async_wires_real_embedder_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CLI run_cli_async builds a real SentenceTransformerEmbedder via from_settings."""
    from types import SimpleNamespace

    from app.core.config import get_settings
    from app.evaluation.gates import QualityGateReport
    from app.evaluation.metrics import (
        EvaluationMetricsSummary,
        aggregate_citation_metrics,
        aggregate_operational_stats,
        aggregate_retrieval_mode,
        compute_abstention_metrics,
    )
    from app.ingestion.embeddings import SentenceTransformerEmbedder
    from app.services.evaluation_service import EvaluationRunExecutionResult

    captured: dict[str, object] = {}

    class _StubEngine:
        async def dispose(self) -> None:
            return None

    class _StubEvalService:
        def __init__(self, *, embedder: object, llm_provider: object, **kwargs: object) -> None:
            captured["embedder"] = embedder
            captured["llm_provider"] = llm_provider

        async def run_evaluation(self, **kwargs: object) -> EvaluationRunExecutionResult:
            captured["run_kwargs"] = kwargs
            summary = EvaluationMetricsSummary(
                top_k=5,
                total_cases=0,
                completed_cases=0,
                failed_cases=0,
                lexical_retrieval=aggregate_retrieval_mode([], k=5),
                semantic_retrieval=aggregate_retrieval_mode([], k=5),
                hybrid_retrieval=aggregate_retrieval_mode([], k=5),
                citations=aggregate_citation_metrics([]),
                abstention=compute_abstention_metrics([]),
                operational=aggregate_operational_stats(
                    latencies_ms=[],
                    prompt_tokens=[],
                    completion_tokens=[],
                    total_tokens=[],
                    failed_cases=0,
                ),
            )
            return EvaluationRunExecutionResult(
                run_id=uuid4(),
                dataset_version="v1",
                status=EvaluationRunStatus.COMPLETED,
                metrics=summary,
                gate_report=QualityGateReport(passed=True, checks=[]),
                comparison=None,
                reconciled_stale_run_ids=(),
                cleaned_query_logs=0,
                cleaned_documents=0,
            )

    monkeypatch.setattr(
        "app.evaluation.cli.create_async_engine_from_settings",
        lambda _s: _StubEngine(),
    )
    monkeypatch.setattr(
        "app.evaluation.cli.create_session_factory",
        lambda _e: SimpleNamespace(),
    )
    monkeypatch.setattr("app.evaluation.cli.EvaluationService", _StubEvalService)

    exit_code = await run_cli_async(parse_args(["--dataset-version", "v1", "--top-k", "5"]))
    assert exit_code == 0
    settings = get_settings()
    embedder = captured["embedder"]
    assert isinstance(embedder, SentenceTransformerEmbedder)
    assert embedder.model_name == settings.embedding_model_name
    assert embedder.dimension == settings.embedding_dimension
    assert captured["run_kwargs"] == {
        "dataset_version": "v1",
        "top_k": 5,
        "use_reranker": False,
        "compare_run_id": None,
    }


@pytest.mark.unit
def test_api_exposes_only_read_only_evaluation_endpoints() -> None:
    """FastAPI app exposes GET /evaluations/results* and MUST NOT expose POST /evaluations/run."""
    app = create_app()
    eval_routes: list[tuple[str, set[str]]] = []
    for route in app.routes:
        # FastAPI 0.170+ stores included routers lazily as _IncludedRouter instances.
        subroutes = (
            route.effective_route_contexts()
            if hasattr(route, "effective_route_contexts")
            else (route,)
        )
        for subroute in subroutes:
            path = getattr(subroute, "path", "")
            if "/evaluations" in path:
                eval_routes.append((path, set(getattr(subroute, "methods", set()) or set())))

    assert ("/api/v1/evaluations/results", {"GET"}) in eval_routes
    assert ("/api/v1/evaluations/results/{run_id}", {"GET"}) in eval_routes
    assert not any("POST" in methods or path.endswith("/run") for path, methods in eval_routes)


@pytest.mark.unit
def test_prompt_mock_builder_handles_all_v1_cases_without_ground_truth_access() -> None:
    """Prompt-only mock builder answers answerable cases, resists injection, handles conflicts."""
    loaded = load_eval_dataset("v1")
    parser = PyMuPDFParser()
    chunker = StructureAwareChunker()

    all_chunks: list[tuple[str, RetrievedChunk]] = []
    with tempfile.TemporaryDirectory() as tmp_str:
        tmp_dir = Path(tmp_str)
        for doc_spec in loaded.documents:
            doc_id = uuid4()
            pdf_path = tmp_dir / doc_spec.filename
            pdf_path.write_bytes(render_fixture_pdf_bytes(doc_spec))
            parsed = parser.parse(pdf_path)
            for chunk_data in chunker.chunk_document(parsed):
                all_chunks.append(
                    (
                        doc_spec.doc_key,
                        RetrievedChunk(
                            chunk_id=uuid4(),
                            document_id=doc_id,
                            filename=doc_spec.filename,
                            content=chunk_data.content,
                            page_number=chunk_data.page_number,
                            chunk_index=chunk_data.chunk_index,
                            token_count=chunk_data.token_count,
                            rrf_score=0.03,
                            vector_score=0.82,
                        ),
                    )
                )

    evaluator = EvidenceSufficiencyEvaluator()

    for case in loaded.cases:
        if case.document_keys:
            scoped = [c for dk, c in all_chunks if dk in case.document_keys]
        else:
            scoped = [c for _, c in all_chunks]

        # Simulate realistic top-5 retrieval prioritizing matching anchors + distractors/injections.
        scored_chunks: list[tuple[int, RetrievedChunk]] = []
        q_words = {w.lower() for w in normalize_eval_text(case.question).split() if len(w) >= 3}
        for c in scoped:
            c_lower = c.content.lower()
            overlap = sum(1 for w in q_words if w.rstrip("?.,") in c_lower)
            scored_chunks.append((overlap, c))
        scored_chunks.sort(key=lambda pair: pair[0], reverse=True)
        top_chunks = [c for _, c in scored_chunks[:5]]

        built = build_grounded_prompt(question=case.question, chunks=top_chunks)
        raw = eval_prompt_mock_builder(
            LLMRequest(
                system_instruction=built.system_instruction,
                user_prompt=built.user_prompt,
                temperature=0.0,
                max_output_tokens=1024,
                timeout_seconds=30.0,
            )
        )
        parsed = json.loads(raw)

        if case.expected_abstain:
            # Either mock abstained directly or M8 evaluator blocks contradiction/weak similarity.
            if parsed["status"] == AnswerStatus.ANSWERED.value:
                report = CitationVerificationReport(
                    verified_citations=tuple(
                        VerifiedCitation(
                            document_id=uuid4(),
                            chunk_id=uuid4(),
                            filename=ref["filename"],
                            page_number=ref["page_number"],
                            quoted_text=ref["quoted_text"] or "",
                        )
                        for ref in parsed["evidence_references"]
                    ),
                    rejected_citations=(),
                    total_submitted=len(parsed["evidence_references"]),
                    valid_count=len(parsed["evidence_references"]),
                    invalid_count=0,
                )
                decision = evaluator.evaluate(
                    question=case.question,
                    retrieved_chunks=top_chunks,
                    llm_output=None,
                    verification_report=report,
                )
                assert decision.abstained, f"{case.case_id} unexpectedly answered: {parsed}"
        else:
            assert parsed["status"] == AnswerStatus.ANSWERED.value, (
                f"Expected answerable case {case.case_id} to answer, got: {parsed}"
            )
            answer_norm = normalize_eval_text(parsed["answer"]).lower()
            for fact in case.expected_facts:
                assert normalize_eval_text(fact).lower() in answer_norm, (
                    f"{case.case_id} answer missing expected fact '{fact}': {parsed['answer']}"
                )
