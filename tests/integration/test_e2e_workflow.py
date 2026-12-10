"""Full-stack API-to-worker integration tests with real PostgreSQL, Redis DB 15, and ARQ."""

from __future__ import annotations

import asyncio
import contextlib
import signal
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from uuid import UUID

import fitz
import pytest
from app.api.dependencies import get_embedder, get_llm_provider
from app.core.config import Settings
from app.core.constants import (
    AnswerStatus,
    DocumentStatus,
    Environment,
    ErrorCode,
    IngestionJobStatus,
    LogFormat,
    QueryLogStatus,
)
from app.db.models.query_log import QueryLog
from app.db.session import create_async_engine_from_settings, create_session_factory
from app.ingestion.chunker import StructureAwareChunker
from app.ingestion.pdf_parser import PyMuPDFParser
from app.ingestion.pipeline import IngestionPipeline
from app.llm.providers.mock import MockLLMProvider
from app.main import create_app
from app.repositories.chunk_repository import ChunkRepository
from app.services.ingestion_service import IngestionService
from app.workers.queue import build_redis_settings, create_redis_pool
from app.workers.tasks import ingest_document_task
from arq.worker import Worker
from fastapi.testclient import TestClient
from frontend.api_client import VeriDocAPIClient
from frontend.config import FrontendSettings
from frontend.exceptions import BackendAPIError
from frontend.models import ChatQueryRequestModel, DocumentStatusResponseModel
from frontend.pages.documents import handle_pdf_upload
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from tests.integration.conftest import (
    assert_isolated_test_database,
    assert_isolated_test_redis,
    get_test_redis_url,
)


class _DeterministicWorkflowEmbedder:
    """Offline 384-dim embedder mapping leave/payout/unrelated domains without HF downloads."""

    model_name = "deterministic-e2e-workflow"
    dimension = 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text_val) for text_val in texts]

    def embed_query(self, query: str) -> list[float]:
        vec = [0.0] * 384
        lowered = query.lower()
        if any(tok in lowered for tok in ("vacation", "leave", "pto", "carryover", "salaried")):
            vec[0] = 1.0
        elif any(tok in lowered for tok in ("expense", "travel", "lodging")):
            vec[1] = 1.0
        else:
            vec[2] = 1.0
        return vec


def _build_pdf_bytes(pages: list[str], *, password: str | None = None) -> bytes:
    """Create a real in-memory PDF payload with PyMuPDF."""
    doc = fitz.open()
    for text_value in pages:
        page = doc.new_page()
        if text_value:
            page.insert_text((72, 72), text_value)
    if password is not None:
        raw = doc.tobytes(
            encryption=fitz.PDF_ENCRYPT_AES_256,
            user_pw=password,
            owner_pw=password,
        )
    else:
        raw = doc.tobytes()
    doc.close()
    return raw


def _make_e2e_settings(integration_db_url: str, tmp_path: Path) -> Settings:
    storage = tmp_path / "storage"
    storage.mkdir(parents=True, exist_ok=True)
    db_url = assert_isolated_test_database(integration_db_url)
    redis_url = assert_isolated_test_redis(get_test_redis_url())
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_name="VeriDoc-E2E-Integration",
        app_env=Environment.TEST,
        log_format=LogFormat.JSON,
        database_url=db_url,  # type: ignore[arg-type]
        redis_url=redis_url,  # type: ignore[arg-type]
        storage_dir=storage,
        max_upload_size_mb=5,
        ingestion_max_retries=1,
        ingestion_retry_delay_seconds=1,
        ingestion_stale_timeout_seconds=60,
    )


@asynccontextmanager
async def _running_arq_worker(settings: Settings):
    """Start a real in-process ARQ Worker, wait for startup readiness, and close cleanly."""
    startup_ready = asyncio.Event()
    startup_errors: list[BaseException] = []
    embedder = _DeterministicWorkflowEmbedder()

    async def _worker_startup(ctx: dict[str, Any]) -> None:
        try:
            engine = create_async_engine_from_settings(settings)
            session_factory = create_session_factory(engine)
            pipeline = IngestionPipeline(
                parser=PyMuPDFParser(),
                chunker=StructureAwareChunker(
                    chunk_size=settings.chunk_size_chars,
                    chunk_overlap=settings.chunk_overlap_chars,
                ),
                embedder=embedder,
            )
            ctx["settings"] = settings
            ctx["db_engine"] = engine
            ctx["ingestion_service"] = IngestionService(
                session_factory=session_factory,
                pipeline=pipeline,
                settings=settings,
            )
        except BaseException as exc:
            startup_errors.append(exc)
            raise
        finally:
            startup_ready.set()

    async def _worker_shutdown(ctx: dict[str, Any]) -> None:
        engine = ctx.get("db_engine")
        if engine is not None:
            await engine.dispose()

    worker = Worker(
        functions=[ingest_document_task],
        redis_settings=build_redis_settings(settings),
        on_startup=_worker_startup,
        on_shutdown=_worker_shutdown,
        handle_signals=False,
        burst=False,
        poll_delay=0.05,
        max_tries=2,
    )
    worker.loop = asyncio.get_running_loop()
    worker_task = asyncio.create_task(worker.main())

    startup_wait_task = asyncio.create_task(startup_ready.wait())
    done, _ = await asyncio.wait(
        {startup_wait_task, worker_task},
        timeout=10.0,
        return_when=asyncio.FIRST_COMPLETED,
    )
    if not startup_wait_task.done():
        startup_wait_task.cancel()
    if startup_errors:
        worker_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await worker_task
        raise startup_errors[0]
    if not startup_ready.is_set() or (worker_task in done and not startup_ready.is_set()):
        if worker_task.done():
            worker_task.result()
        raise RuntimeError("Timed out waiting for ARQ worker startup readiness.")

    try:
        yield worker, worker_task
    finally:
        if hasattr(signal, "SIGUSR1"):
            with contextlib.suppress(asyncio.CancelledError):
                await worker.close()
        else:
            if not worker_task.done():
                worker_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await worker_task
            if worker.tasks:
                await asyncio.gather(*worker.tasks.values(), return_exceptions=True)
            if worker._pool is not None:
                with contextlib.suppress(Exception):
                    await worker.pool.delete(worker.health_check_key)
                await worker.pool.close(close_connection_pool=True)
                worker._pool = None
            await _worker_shutdown(worker.ctx)


async def _poll_status_async(
    fe_client: VeriDocAPIClient,
    document_id: UUID,
    worker_task: asyncio.Task[None],
    *,
    timeout_seconds: float = 15.0,
) -> DocumentStatusResponseModel:
    """Poll GET /documents/{id}/status asynchronously without blocking the worker loop."""
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    while True:
        status_resp = fe_client.get_document_status(document_id)
        if status_resp.document_status in (DocumentStatus.COMPLETED, DocumentStatus.FAILED):
            return status_resp
        if worker_task.done():
            worker_task.result()
            raise RuntimeError("ARQ worker stopped unexpectedly before ingestion finished.")
        if asyncio.get_running_loop().time() >= deadline:
            raise TimeoutError(
                f"Document {document_id} stayed {status_resp.document_status} "
                f"past {timeout_seconds}s"
            )
        await asyncio.sleep(0.05)


@pytest.mark.integration
async def test_api_to_worker_e2e_upload_ingest_query_citation_abstention_and_delete(
    integration_db_url: str,
    db_engine: AsyncEngine,
    tmp_path: Path,
) -> None:
    """Full upload -> real Redis/ARQ worker -> grounded Q&A/abstention -> cascade delete."""
    settings = _make_e2e_settings(integration_db_url, tmp_path)
    redis_pool = await create_redis_pool(settings)
    await redis_pool.flushdb()

    app = create_app(settings=settings)
    app.dependency_overrides[get_embedder] = lambda: _DeterministicWorkflowEmbedder()
    app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider()

    pdf_bytes = _build_pdf_bytes(
        [
            (
                "Acme HR Policy 2026: Full-time salaried employees accrue 22 days of paid "
                "vacation per calendar year and up to 5 unused days carry over until March 31."
            ),
            "Travel and Lodging Guidelines: Standard domestic hotel allowance is capped at $280.",
        ]
    )

    try:
        async with _running_arq_worker(settings) as (_worker, worker_task):
            with TestClient(app, raise_server_exceptions=False) as test_client:
                fe_client = VeriDocAPIClient(
                    settings=FrontendSettings(
                        _env_file=None,  # type: ignore[call-arg]
                        backend_base_url="http://testserver",
                    ),
                    client=test_client,
                )

                # 1. Upload via frontend client with path-traversal filename.
                uploaded = handle_pdf_upload(
                    client=fe_client,
                    filename="../../policies/acme_pto_e2e.pdf",
                    content=pdf_bytes,
                )
                assert uploaded.filename == "acme_pto_e2e.pdf"
                assert uploaded.status == DocumentStatus.QUEUED
                doc_id = uploaded.document_id
                stored_pdf = settings.storage_dir / f"{doc_id}.pdf"
                assert stored_pdf.exists()

                # 2. Wait for real ARQ worker processing via Redis DB 15.
                final_status = await _poll_status_async(fe_client, doc_id, worker_task)
                assert final_status.document_status == DocumentStatus.COMPLETED.value
                assert final_status.job_status == IngestionJobStatus.COMPLETED.value
                assert final_status.error_message is None

                doc_meta = fe_client.get_document(doc_id)
                assert doc_meta.page_count == 2

                # 3. Answerable query verifies citation provenance (not semantic entailment).
                answer_resp = fe_client.query_documents(
                    ChatQueryRequestModel(
                        question="How many days of paid vacation do salaried employees accrue?",
                        document_ids=[doc_id],
                        top_k=5,
                    )
                )
                assert answer_resp.status.value == AnswerStatus.ANSWERED.value
                assert answer_resp.abstained is False
                assert len(answer_resp.citations) == 1
                citation = answer_resp.citations[0]
                assert citation.document_id == doc_id
                assert citation.filename == "acme_pto_e2e.pdf"
                assert citation.page_number == 1
                assert "22 days of paid vacation" in citation.quoted_text

                # 4. Unanswerable off-topic query triggers evidence-based abstention.
                abstain_resp = fe_client.query_documents(
                    ChatQueryRequestModel(
                        question="What is the nuclear submarine reactor refueling interval?",
                        document_ids=[doc_id],
                        top_k=5,
                    )
                )
                assert abstain_resp.status.value == AnswerStatus.INSUFFICIENT_EVIDENCE.value
                assert abstain_resp.abstained is True
                assert abstain_resp.abstention_reason is not None
                assert abstain_resp.citations == []

                # Verify query logs recorded both outcomes accurately.
                session_factory = async_sessionmaker(
                    bind=db_engine, class_=AsyncSession, expire_on_commit=False
                )
                async with session_factory() as session:
                    chunk_count = await ChunkRepository(
                        session, embedding_dimension=384
                    ).count_chunks_by_document(doc_id)
                    assert chunk_count == 2

                    logs = list(
                        (
                            await session.scalars(
                                select(QueryLog).order_by(QueryLog.created_at.asc())
                            )
                        ).all()
                    )
                    assert len(logs) == 2
                    assert logs[0].status == QueryLogStatus.SUCCEEDED.value
                    assert logs[1].status == QueryLogStatus.INSUFFICIENT_EVIDENCE.value

                # 5. Delete document cleanly via API and verify full cascade + disk cleanup.
                fe_client.delete_document(doc_id)
                assert not stored_pdf.exists()
                with pytest.raises(BackendAPIError) as missing_exc:
                    fe_client.get_document(doc_id)
                assert missing_exc.value.status_code == 404
                assert missing_exc.value.code == ErrorCode.DOCUMENT_NOT_FOUND

                async with db_engine.connect() as conn:
                    for table_name, col_name in (
                        ("documents", "id"),
                        ("document_chunks", "document_id"),
                        ("ingestion_jobs", "document_id"),
                    ):
                        cnt = (
                            await conn.execute(
                                text(f"SELECT count(*) FROM {table_name} WHERE {col_name} = :did"),
                                {"did": str(doc_id)},
                            )
                        ).scalar_one()
                        assert cnt == 0
    finally:
        await redis_pool.flushdb()
        await redis_pool.aclose()


@pytest.mark.integration
async def test_api_to_worker_encrypted_and_empty_pdf_failures_leave_zero_chunks(
    integration_db_url: str,
    db_engine: AsyncEngine,
    tmp_path: Path,
) -> None:
    """Encrypted and zero-text PDFs transition to FAILED with sanitized messages and 0 chunks."""
    settings = _make_e2e_settings(integration_db_url, tmp_path)
    redis_pool = await create_redis_pool(settings)
    await redis_pool.flushdb()

    app = create_app(settings=settings)
    encrypted_pdf = _build_pdf_bytes(["Secret encrypted policy."], password="owner-secret")
    empty_pdf = _build_pdf_bytes([""])

    try:
        async with _running_arq_worker(settings) as (_worker, worker_task):
            with TestClient(app, raise_server_exceptions=False) as test_client:
                fe_client = VeriDocAPIClient(
                    settings=FrontendSettings(
                        _env_file=None,  # type: ignore[call-arg]
                        backend_base_url="http://testserver",
                    ),
                    client=test_client,
                )

                session_factory = async_sessionmaker(
                    bind=db_engine, class_=AsyncSession, expire_on_commit=False
                )

                for filename, payload in (
                    ("encrypted_policy.pdf", encrypted_pdf),
                    ("blank_scan.pdf", empty_pdf),
                ):
                    uploaded = handle_pdf_upload(
                        client=fe_client,
                        filename=filename,
                        content=payload,
                    )
                    final_status = await _poll_status_async(
                        fe_client,
                        uploaded.document_id,
                        worker_task,
                    )
                    assert final_status.document_status == DocumentStatus.FAILED.value
                    assert final_status.job_status == IngestionJobStatus.FAILED.value
                    assert final_status.error_message is not None
                    assert str(settings.storage_dir) not in final_status.error_message

                    async with session_factory() as session:
                        cnt = await ChunkRepository(
                            session, embedding_dimension=384
                        ).count_chunks_by_document(uploaded.document_id)
                        assert cnt == 0

                    fe_client.delete_document(uploaded.document_id)
                    assert not (settings.storage_dir / f"{uploaded.document_id}.pdf").exists()
    finally:
        await redis_pool.flushdb()
        await redis_pool.aclose()
