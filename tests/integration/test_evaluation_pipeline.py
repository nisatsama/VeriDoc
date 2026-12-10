"""PostgreSQL integration tests for M9 evaluation lifecycle, crash safety, and API."""

from __future__ import annotations

import asyncio
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
from app.core.config import Settings
from app.core.constants import (
    DocumentStatus,
    Environment,
    EvaluationRunStatus,
    LogFormat,
    QueryLogStatus,
)
from app.db.models.document import Document
from app.db.models.evaluation_run import EvaluationRun
from app.db.models.query_log import QueryLog
from app.evaluation.mock_adapter import eval_prompt_mock_builder
from app.ingestion.chunker import DocumentChunkData
from app.ingestion.embeddings import SentenceTransformerEmbedder
from app.llm.provider import LLMRequest
from app.llm.providers.mock import MockLLMProvider
from app.repositories.chunk_repository import ChunkRepository
from app.repositories.evaluation_repository import EvaluationRepository
from app.services.evaluation_service import EvaluationService
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker


@pytest.fixture(scope="module")
def bge_embedder() -> SentenceTransformerEmbedder:
    """Shared real BGE-small-en-v1.5 embedder for end-to-end PG evaluation tests."""
    return SentenceTransformerEmbedder(model_name="BAAI/bge-small-en-v1.5")


def _eval_settings(
    integration_db_url: str,
    storage_dir: Path,
    *,
    heartbeat_interval_seconds: float = 0.2,
    stale_timeout_seconds: int = 300,
) -> Settings:
    return Settings(
        app_env=Environment.TEST,
        log_format=LogFormat.CONSOLE,
        database_url=integration_db_url,
        storage_dir=storage_dir,
        embedding_model_name="BAAI/bge-small-en-v1.5",
        retrieval_top_k=5,
        reranker_enabled=False,
        eval_heartbeat_interval_seconds=heartbeat_interval_seconds,
        eval_stale_timeout_seconds=stale_timeout_seconds,
    )


async def _seed_user_document_and_log(
    session_factory: async_sessionmaker[AsyncSession],
) -> tuple[uuid.UUID, uuid.UUID]:
    """Create pre-existing user document, chunk, and query_log that evaluation must never touch."""
    user_doc_id = uuid.uuid4()
    user_qlog_id = uuid.uuid4()
    async with session_factory() as session:
        session.add(
            Document(
                id=user_doc_id,
                filename="user_contract.pdf",
                checksum=uuid.uuid4().hex + uuid.uuid4().hex,
                storage_path=f"user/{user_doc_id}.pdf",
                file_size=512,
                content_type="application/pdf",
                status=DocumentStatus.COMPLETED.value,
                page_count=1,
            )
        )
        await session.flush()
        chunk_repo = ChunkRepository(session, embedding_dimension=384)
        await chunk_repo.replace_document_chunks(
            user_doc_id,
            [
                DocumentChunkData(
                    chunk_index=0,
                    page_number=1,
                    content=(
                        "User confidential sabbatical leave applications require 15 days notice."
                    ),
                    token_count=9,
                )
            ],
            [[0.0] * 383 + [1.0]],
        )
        session.add(
            QueryLog(
                id=user_qlog_id,
                request_id="user-req-1",
                question="User question",
                document_ids=[str(user_doc_id)],
                retrieved_chunk_ids=[],
                answer="User answer",
                abstained=False,
                citations=[],
                invalid_citation_count=0,
                provider="mock",
                model="mock",
                status=QueryLogStatus.SUCCEEDED.value,
                latency_ms=10,
            )
        )
        await session.commit()
    return user_doc_id, user_qlog_id


class _DeterministicEvalEmbedder:
    """Offline 384-dim deterministic embedder for lifecycle/heartbeat integration tests."""

    model_name = "deterministic-eval-lifecycle"
    dimension = 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        vec = [0.0] * 384
        lowered = query.lower()
        if "leave" in lowered or "pto" in lowered or "sabbatical" in lowered:
            vec[0] = 1.0
        elif "expense" in lowered or "lodging" in lowered or "hotel" in lowered:
            vec[1] = 1.0
        else:
            vec[2] = 1.0
        return vec


@pytest.mark.integration
@pytest.mark.model_integration
async def test_full_v1_evaluation_with_real_pgvector_fts_and_isolation(
    db_engine: AsyncEngine,
    integration_db_url: str,
    integration_client: TestClient,
    bge_embedder: SentenceTransformerEmbedder,
    tmp_path: Path,
) -> None:
    """Full 36-case v1 eval runs end-to-end, cleans only own rows, and serves read-only API."""
    session_factory = async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)
    user_doc_id, user_qlog_id = await _seed_user_document_and_log(session_factory)

    settings = _eval_settings(integration_db_url, tmp_path / "storage")
    llm = MockLLMProvider(model_name="mock-eval-v1", response_builder=eval_prompt_mock_builder)
    service = EvaluationService(
        session_factory=session_factory,
        embedder=bge_embedder,
        llm_provider=llm,
        settings=settings,
    )

    result = await service.run_evaluation(dataset_version="v1")

    assert result.status == EvaluationRunStatus.COMPLETED
    assert result.metrics.total_cases == 36
    assert result.metrics.completed_cases == 36
    assert result.metrics.failed_cases == 0
    assert result.metrics.hybrid_retrieval.eligible_cases == 26
    assert result.metrics.hybrid_retrieval.recall_at_k == pytest.approx(1.0)
    assert result.metrics.citations.citation_validity_rate == pytest.approx(1.0)
    assert result.metrics.citations.invalid_citation_rate == pytest.approx(0.0)
    assert result.metrics.abstention.recall == pytest.approx(1.0)
    assert result.metrics.abstention.false_answer_rate == pytest.approx(0.0)
    assert result.metrics.faithfulness_score is None
    assert len(result.gate_report.checks) == 8
    # Quality gates honestly flag M8's multi-chunk false-abstention rate (> 0.15) on top-5 hits.
    false_abs_gate = next(
        c for c in result.gate_report.checks if c.gate_name == "false_abstention_rate"
    )
    assert false_abs_gate.passed is (result.metrics.abstention.false_abstention_rate <= 0.15)
    assert result.cleaned_documents == 4
    assert result.cleaned_query_logs == 36

    # Contradiction case eval-036 must abstain due to 15 days vs 25 days across two docs.
    async with session_factory() as session:
        repo = EvaluationRepository(session)
        stored_run = await repo.get_by_id(result.run_id)
        assert stored_run is not None
        assert len(stored_run.sample_results) == 36
        eval_036 = next(s for s in stored_run.sample_results if s["case_id"] == "eval-036")
        assert eval_036["actual_abstain"] is True

        # Only user document and user query_log remain in PostgreSQL.
        doc_ids = list((await session.scalars(select(Document.id))).all())
        qlog_ids = list((await session.scalars(select(QueryLog.id))).all())
        assert doc_ids == [user_doc_id]
        assert qlog_ids == [user_qlog_id]

        # Idempotent second cleanup call deletes 0 rows.
        assert await repo.delete_run_owned_artifacts(result.run_id) == (0, 0)

    # Read-only API endpoints serve historical self-contained results after fixture cleanup.
    list_res = integration_client.get("/api/v1/evaluations/results")
    assert list_res.status_code == 200
    list_body = list_res.json()
    assert list_body["total"] == 1
    assert list_body["items"][0]["run_id"] == str(result.run_id)

    detail_res = integration_client.get(f"/api/v1/evaluations/results/{result.run_id}")
    assert detail_res.status_code == 200
    detail_body = detail_res.json()
    assert detail_body["metrics"]["hybrid_retrieval"]["eligible_cases"] == 26
    assert len(detail_body["sample_results"]) == 36

    # Ensure unrequested POST execution endpoint does NOT exist.
    post_res = integration_client.post("/api/v1/evaluations/run", json={"dataset_version": "v1"})
    assert post_res.status_code in (404, 405)

    # Baseline comparison run against Run 1 produces zero regressions.
    second_result = await service.run_evaluation(
        dataset_version="v1",
        compare_run_id=result.run_id,
    )
    assert second_result.comparison is not None
    assert second_result.comparison.has_regressions is False


@pytest.mark.integration
async def test_crash_scenarios_stale_recovery_and_concurrency_guards(
    db_engine: AsyncEngine,
) -> None:
    """All 5 crash scenarios, SKIP LOCKED concurrency, and completed-run safety hold."""
    session_factory = async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)
    user_doc_id, user_qlog_id = await _seed_user_document_and_log(session_factory)
    old_heartbeat = datetime.now(UTC) - timedelta(seconds=600)

    # Scenario 1: Crash before fixture ingestion.
    run1_id = uuid.uuid4()
    # Scenario 2: Crash during fixture ingestion (owns 1 fixture doc, 0 query_logs).
    run2_id = uuid.uuid4()
    crash_doc_id = uuid.uuid4()
    # Scenario 3: Crash mid-case after partial sample_results & orphaned eval query_log.
    run3_id = uuid.uuid4()
    crash_qlog_id = uuid.uuid4()
    crash_doc3_id = uuid.uuid4()
    # Scenario 4: Already COMPLETED run with old timestamp must NEVER be overwritten.
    completed_run_id = uuid.uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                Document(
                    id=crash_doc_id,
                    filename="crash_fixture_2.pdf",
                    checksum="a" * 64,
                    storage_path=f"eval/{crash_doc_id}.pdf",
                    file_size=100,
                    content_type="application/pdf",
                    status=DocumentStatus.COMPLETED.value,
                    page_count=1,
                ),
                Document(
                    id=crash_doc3_id,
                    filename="crash_fixture_3.pdf",
                    checksum="b" * 64,
                    storage_path=f"eval/{crash_doc3_id}.pdf",
                    file_size=100,
                    content_type="application/pdf",
                    status=DocumentStatus.COMPLETED.value,
                    page_count=1,
                ),
            ]
        )
        await session.flush()
        session.add(
            QueryLog(
                id=crash_qlog_id,
                request_id="eval-crash-1",
                question="Eval orphan question",
                document_ids=[str(crash_doc3_id)],
                retrieved_chunk_ids=[],
                answer="",
                abstained=True,
                citations=[],
                invalid_citation_count=0,
                provider="mock",
                model="mock",
                status=QueryLogStatus.FAILED.value,
                latency_ms=5,
            )
        )
        session.add_all(
            [
                EvaluationRun(
                    id=run1_id,
                    dataset_version="v1",
                    status=EvaluationRunStatus.RUNNING.value,
                    heartbeat_at=old_heartbeat,
                ),
                EvaluationRun(
                    id=run2_id,
                    dataset_version="v1",
                    status=EvaluationRunStatus.RUNNING.value,
                    heartbeat_at=old_heartbeat,
                    fixture_document_ids=[str(crash_doc_id)],
                ),
                EvaluationRun(
                    id=run3_id,
                    dataset_version="v1",
                    status=EvaluationRunStatus.RUNNING.value,
                    heartbeat_at=old_heartbeat,
                    fixture_document_ids=[str(crash_doc3_id)],
                    eval_query_log_ids=[str(crash_qlog_id)],
                    sample_results=[{"case_id": "eval-001", "status": "COMPLETED"}],
                ),
                EvaluationRun(
                    id=completed_run_id,
                    dataset_version="v1",
                    status=EvaluationRunStatus.COMPLETED.value,
                    heartbeat_at=old_heartbeat,
                    completed_at=old_heartbeat,
                    metrics={"total_cases": 36},
                ),
            ]
        )
        await session.commit()

    async def _reconcile_worker() -> list[uuid.UUID]:
        async with session_factory() as s:
            return await EvaluationRepository(s).reconcile_stale_running_runs(
                stale_timeout_seconds=120
            )

    res_a, res_b = await asyncio.gather(_reconcile_worker(), _reconcile_worker())
    combined = res_a + res_b
    # SKIP LOCKED guarantees each stale run is reconciled at most once across workers.
    assert sorted(combined) == sorted([run1_id, run2_id, run3_id])
    assert len(combined) == 3

    async with session_factory() as session:
        repo = EvaluationRepository(session)
        for stale_id in (run1_id, run2_id, run3_id):
            row = await repo.get_by_id(stale_id)
            assert row is not None
            assert row.status == EvaluationRunStatus.FAILED.value
            assert row.completed_at is not None

        run3_row = await repo.get_by_id(run3_id)
        assert run3_row is not None
        assert len(run3_row.sample_results) == 1

        completed_row = await repo.get_by_id(completed_run_id)
        assert completed_row is not None
        assert completed_row.status == EvaluationRunStatus.COMPLETED.value
        assert await repo.touch_heartbeat(completed_run_id) is False

        # Crash fixtures and query logs deleted, while user rows survive completely intact.
        remaining_docs = list((await session.scalars(select(Document.id))).all())
        remaining_qlogs = list((await session.scalars(select(QueryLog.id))).all())
        assert remaining_docs == [user_doc_id]
        assert remaining_qlogs == [user_qlog_id]


@pytest.mark.integration
async def test_long_running_active_evaluation_heartbeat_prevents_false_stale_failure(
    db_engine: AsyncEngine,
    integration_db_url: str,
    tmp_path: Path,
) -> None:
    """Periodic background heartbeat keeps long-running slow cases alive past stale timeout."""
    session_factory = async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)
    settings = _eval_settings(
        integration_db_url,
        tmp_path / "slow_storage",
        heartbeat_interval_seconds=0.1,
    )

    class _SlowMockProvider(MockLLMProvider):
        async def generate(self, request: LLMRequest):  # type: ignore[override]
            if not self.requests:
                # Delay the first case beyond 1.0s while 0.1s heartbeat refreshes heartbeat_at.
                await asyncio.sleep(1.3)
            return await super().generate(request)

    slow_llm = _SlowMockProvider(
        model_name="mock-eval-slow",
        response_builder=eval_prompt_mock_builder,
    )
    service = EvaluationService(
        session_factory=session_factory,
        embedder=_DeterministicEvalEmbedder(),
        llm_provider=slow_llm,
        settings=settings,
    )

    async def _concurrent_reconciler(target_run_id_ready: asyncio.Event) -> list[uuid.UUID]:
        await target_run_id_ready.wait()
        await asyncio.sleep(0.6)
        async with session_factory() as s:
            return await EvaluationRepository(s).reconcile_stale_running_runs(
                stale_timeout_seconds=1
            )

    # Start evaluation in background and run stale reconciler(timeout=1s) mid-execution.
    ready = asyncio.Event()
    orig_create = EvaluationRepository.create_run

    async def _wrapped_create(self: EvaluationRepository, run: EvaluationRun) -> EvaluationRun:
        res = await orig_create(self, run)
        ready.set()
        return res

    EvaluationRepository.create_run = _wrapped_create  # type: ignore[method-assign]
    try:
        eval_task = asyncio.create_task(service.run_evaluation(dataset_version="v1"))
        reconcile_task = asyncio.create_task(_concurrent_reconciler(ready))

        reconciled, eval_result = await asyncio.gather(reconcile_task, eval_task)
    finally:
        EvaluationRepository.create_run = orig_create  # type: ignore[method-assign]

    assert reconciled == []
    assert eval_result.status == EvaluationRunStatus.COMPLETED
    assert eval_result.metrics.completed_cases == 36
    async with session_factory() as session:
        count_docs = await session.scalar(select(func.count(Document.id)))
        assert count_docs == 0


@pytest.mark.integration
@pytest.mark.asyncio
async def test_evaluation_api_boundaries_filters_pagination_and_404(
    db_engine: AsyncEngine,
    integration_client: TestClient,
) -> None:
    """Verify evaluation API pagination, version filtering, 404/422 handling, and no POST /run."""
    session_factory = async_sessionmaker(db_engine, class_=AsyncSession, expire_on_commit=False)
    base_time = datetime.now(UTC) - timedelta(minutes=10)
    run_old_v1 = uuid.uuid4()
    run_mid_v2 = uuid.uuid4()
    run_new_v1 = uuid.uuid4()

    async with session_factory() as session:
        session.add_all(
            [
                EvaluationRun(
                    id=run_old_v1,
                    dataset_version="v1",
                    status=EvaluationRunStatus.COMPLETED.value,
                    created_at=base_time,
                    heartbeat_at=base_time,
                    completed_at=base_time,
                    sample_results=[{"case_id": "eval-001", "status": "COMPLETED"}],
                ),
                EvaluationRun(
                    id=run_mid_v2,
                    dataset_version="v2",
                    status=EvaluationRunStatus.FAILED.value,
                    created_at=base_time + timedelta(minutes=1),
                    heartbeat_at=base_time + timedelta(minutes=1),
                    completed_at=base_time + timedelta(minutes=1),
                    failure_summary="Simulated timeout",
                    sample_results=[{"case_id": "eval-101", "status": "FAILED"}],
                ),
                EvaluationRun(
                    id=run_new_v1,
                    dataset_version="v1",
                    status=EvaluationRunStatus.COMPLETED.value,
                    created_at=base_time + timedelta(minutes=2),
                    heartbeat_at=base_time + timedelta(minutes=2),
                    completed_at=base_time + timedelta(minutes=2),
                    sample_results=[{"case_id": "eval-002", "status": "COMPLETED"}],
                ),
            ]
        )
        await session.commit()

    page_resp = integration_client.get("/api/v1/evaluations/results?limit=1&offset=1")
    assert page_resp.status_code == 200
    page_body = page_resp.json()
    assert page_body["total"] == 3
    assert page_body["limit"] == 1
    assert page_body["offset"] == 1
    assert len(page_body["items"]) == 1
    assert page_body["items"][0]["run_id"] == str(run_mid_v2)
    assert "sample_results" not in page_body["items"][0]

    v1_resp = integration_client.get("/api/v1/evaluations/results?dataset_version=v1")
    assert v1_resp.status_code == 200
    v1_body = v1_resp.json()
    assert v1_body["total"] == 2
    assert [item["run_id"] for item in v1_body["items"]] == [str(run_new_v1), str(run_old_v1)]

    detail_resp = integration_client.get(f"/api/v1/evaluations/results/{run_mid_v2}")
    assert detail_resp.status_code == 200
    assert detail_resp.json()["sample_results"] == [{"case_id": "eval-101", "status": "FAILED"}]

    for bad_query in ("limit=0", "limit=101", "offset=-1"):
        bad_resp = integration_client.get(f"/api/v1/evaluations/results?{bad_query}")
        assert bad_resp.status_code == 422
        assert bad_resp.json()["error"]["code"] == "VALIDATION_ERROR"

    missing_resp = integration_client.get(f"/api/v1/evaluations/results/{uuid.uuid4()}")
    assert missing_resp.status_code == 404
    assert missing_resp.json()["error"]["code"] == "NOT_FOUND"

    invalid_uuid_resp = integration_client.get("/api/v1/evaluations/results/not-a-uuid")
    assert invalid_uuid_resp.status_code == 422
    assert invalid_uuid_resp.json()["error"]["code"] == "VALIDATION_ERROR"

    post_run_resp = integration_client.post("/api/v1/evaluations/run")
    assert post_run_resp.status_code in {404, 405}
