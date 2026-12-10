"""Integration tests for asynchronous ingestion, Redis/ARQ queueing, retries, and recovery."""

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import fitz
import numpy as np
import pytest
from app.api.dependencies import get_ingestion_queue
from app.core.config import Settings
from app.core.constants import DocumentStatus, Environment, ErrorCode, IngestionJobStatus, LogFormat
from app.core.exceptions import EmbeddingError
from app.ingestion.chunker import StructureAwareChunker
from app.ingestion.embeddings import SentenceTransformerEmbedder
from app.ingestion.pdf_parser import PyMuPDFParser
from app.ingestion.pipeline import IngestionPipeline
from app.main import create_app
from app.repositories.chunk_repository import ChunkRepository
from app.services.ingestion_service import ExecutionOutcome, IngestionService
from app.workers.queue import ArqIngestionQueue, check_redis_health, create_redis_pool
from app.workers.tasks import ingest_document_task
from arq import Retry
from arq.jobs import Job, JobStatus
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession, async_sessionmaker

from tests.integration.conftest import assert_isolated_test_redis, get_test_redis_url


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


class _DeterministicTestEncoder:
    """Fast deterministic encoder producing distinct 384-dim unit vectors by keyword."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,  # noqa: ARG002
        normalize_embeddings: bool = True,  # noqa: ARG002
        convert_to_numpy: bool = True,  # noqa: ARG002
        show_progress_bar: bool = False,  # noqa: ARG002
    ) -> Any:
        rows = []
        for text_val in sentences:
            vec = np.zeros(384, dtype=np.float32)
            lowered = text_val.lower()
            if "leave" in lowered:
                vec[0] = 1.0
            elif "expense" in lowered:
                vec[1] = 1.0
            else:
                vec[2] = 1.0
            rows.append(vec)
        return np.vstack(rows)


class _FlakyEmbedder:
    """Embedder that fails N times before delegating to a deterministic embedder."""

    def __init__(self, fail_times: int) -> None:
        self._fail_times = fail_times
        self.calls = 0
        self._delegate = SentenceTransformerEmbedder(model=_DeterministicTestEncoder())

    @property
    def model_name(self) -> str:
        return "flaky-test-model"

    @property
    def dimension(self) -> int:
        return 384

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.calls += 1
        if self.calls <= self._fail_times:
            raise EmbeddingError("Transient model timeout on secret internal host 10.0.0.5")
        return self._delegate.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        return self._delegate.embed_query(query)


def _make_async_settings(integration_db_url: str, tmp_path: Path) -> Settings:
    storage = tmp_path / "storage"
    storage.mkdir(parents=True, exist_ok=True)
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_name="VeriDoc-Async-Integration",
        app_env=Environment.TEST,
        log_format=LogFormat.JSON,
        database_url=integration_db_url,  # type: ignore[arg-type]
        redis_url=get_test_redis_url(),  # type: ignore[arg-type]
        storage_dir=storage,
        max_upload_size_mb=5,
        ingestion_max_retries=2,
        ingestion_retry_delay_seconds=1,
        ingestion_stale_timeout_seconds=60,
    )


@pytest.mark.integration
async def test_live_redis_enqueue_and_worker_task_end_to_end(
    integration_db_url: str,
    db_engine: AsyncEngine,
    tmp_path: Path,
) -> None:
    """Upload enqueues to live Redis and ARQ task completes parsing, chunking, and pgvector save."""
    settings = _make_async_settings(integration_db_url, tmp_path)
    assert_isolated_test_redis(settings.redis_url.get_secret_value())
    redis_pool = await create_redis_pool(settings)
    await redis_pool.flushdb()

    try:
        assert await check_redis_health(redis_pool) is True

        app = create_app(settings=settings)
        pdf_bytes = _build_pdf_bytes(
            [
                "Employees are eligible for paid leave after twelve months.",
                "Expense reports must be submitted within thirty days.",
            ]
        )

        with TestClient(app, raise_server_exceptions=False) as client:
            health = client.get("/health")
            assert health.status_code == 200
            assert health.json() == {"status": "ok", "checks": {"database": "ok", "redis": "ok"}}

            upload_resp = client.post(
                "/api/v1/documents/upload",
                files={"file": ("policy.pdf", pdf_bytes, "application/pdf")},
            )
            assert upload_resp.status_code == 202
            payload = upload_resp.json()
            assert payload["status"] == "QUEUED"
            doc_id = payload["document_id"]
            job_id = payload["job_id"]

            queued_job = Job(f"ingest:{job_id}", redis_pool)
            assert await queued_job.status() == JobStatus.queued

            session_factory = async_sessionmaker(
                bind=db_engine, class_=AsyncSession, expire_on_commit=False
            )
            pipeline = IngestionPipeline(
                parser=PyMuPDFParser(),
                chunker=StructureAwareChunker(chunk_size=500, chunk_overlap=50),
                embedder=SentenceTransformerEmbedder(model=_DeterministicTestEncoder()),
            )
            service = IngestionService(
                session_factory=session_factory,
                pipeline=pipeline,
                settings=settings,
            )

            ctx = {"ingestion_service": service, "settings": settings}
            summary = await ingest_document_task(ctx, doc_id, job_id)
            assert summary == {
                "outcome": "COMPLETED",
                "attempts": 1,
                "page_count": 2,
                "chunk_count": 2,
            }

            status_resp = client.get(f"/api/v1/documents/{doc_id}/status")
            assert status_resp.status_code == 200
            status_data = status_resp.json()
            assert status_data["document_status"] == "COMPLETED"
            assert status_data["job_status"] == "COMPLETED"
            assert status_data["attempts"] == 1
            assert status_data["error_message"] is None
            assert status_data["started_at"] is not None
            assert status_data["completed_at"] is not None

            # Duplicate worker execution must safely no-op without adding chunks or attempts.
            dup_summary = await ingest_document_task(ctx, doc_id, job_id)
            assert dup_summary["outcome"] == "SKIPPED_ALREADY_COMPLETED"
            assert dup_summary["attempts"] == 1

            async with session_factory() as session:
                chunk_repo = ChunkRepository(session, embedding_dimension=384)
                assert await chunk_repo.count_chunks_by_document(UUID(doc_id)) == 2
                query_vec = SentenceTransformerEmbedder(
                    model=_DeterministicTestEncoder()
                ).embed_query("leave eligibility")
                hits = await chunk_repo.search_similar(query_vec, top_k=2)
                assert "paid leave" in hits[0].content
                assert hits[0].page_number == 1
    finally:
        await redis_pool.flushdb()
        await redis_pool.aclose()


@pytest.mark.integration
async def test_transient_retry_and_terminal_failure_leave_no_orphan_chunks(
    integration_db_url: str,
    db_engine: AsyncEngine,
    tmp_path: Path,
) -> None:
    """Transient errors retry safely; exhausting retries marks FAILED with zero chunks."""
    settings = _make_async_settings(integration_db_url, tmp_path)
    assert_isolated_test_redis(settings.redis_url.get_secret_value())
    redis_pool = await create_redis_pool(settings)
    await redis_pool.flushdb()

    try:
        app = create_app(settings=settings)
        pdf_bytes = _build_pdf_bytes(["Employees receive paid leave."])

        with TestClient(app, raise_server_exceptions=False) as client:
            upload_resp = client.post(
                "/api/v1/documents/upload",
                files={"file": ("retry.pdf", pdf_bytes, "application/pdf")},
            )
            assert upload_resp.status_code == 202
            doc_id = upload_resp.json()["document_id"]
            job_id = upload_resp.json()["job_id"]

            session_factory = async_sessionmaker(
                bind=db_engine, class_=AsyncSession, expire_on_commit=False
            )

            # Seed an orphan chunk prior to failure to verify failed runs clean it up.
            async with db_engine.begin() as conn:
                dummy_vec = "[" + ",".join(["0.0"] * 384) + "]"
                await conn.execute(
                    text(
                        """
                        INSERT INTO document_chunks (
                            id, document_id, content, page_number, chunk_index, embedding
                        )
                        VALUES (:cid, :did, 'stale chunk', 1, 99, CAST(:emb AS vector))
                        """
                    ),
                    {"cid": str(uuid4()), "did": doc_id, "emb": dummy_vec},
                )

            flaky_pipeline = IngestionPipeline(
                parser=PyMuPDFParser(),
                chunker=StructureAwareChunker(chunk_size=500, chunk_overlap=50),
                embedder=_FlakyEmbedder(fail_times=1),
            )
            flaky_service = IngestionService(
                session_factory=session_factory,
                pipeline=flaky_pipeline,
                settings=settings,
            )
            ctx = {"ingestion_service": flaky_service, "settings": settings}

            with pytest.raises(Retry):
                await ingest_document_task(ctx, doc_id, job_id)

            mid_status = client.get(f"/api/v1/documents/{doc_id}/status").json()
            assert mid_status["document_status"] == "QUEUED"
            assert mid_status["job_status"] == "QUEUED"
            assert mid_status["attempts"] == 1
            assert mid_status["error_message"] == "Failed to generate document embeddings."
            assert "10.0.0.5" not in mid_status["error_message"]

            async with session_factory() as session:
                assert await ChunkRepository(session).count_chunks_by_document(UUID(doc_id)) == 0

            # Second attempt succeeds.
            done = await ingest_document_task(ctx, doc_id, job_id)
            assert done["outcome"] == "COMPLETED"
            assert done["attempts"] == 2

            # Now test exhausting max_retries on a separate PDF.
            pdf_bytes_2 = _build_pdf_bytes(["Another document for exhaustion."])
            up2 = client.post(
                "/api/v1/documents/upload",
                files={"file": ("exhaust.pdf", pdf_bytes_2, "application/pdf")},
            )
            doc2_id = up2.json()["document_id"]
            job2_id = up2.json()["job_id"]

            always_fail_service = IngestionService(
                session_factory=session_factory,
                pipeline=IngestionPipeline(
                    parser=PyMuPDFParser(),
                    chunker=StructureAwareChunker(chunk_size=500, chunk_overlap=50),
                    embedder=_FlakyEmbedder(fail_times=10),
                ),
                settings=settings,
            )
            fail_ctx = {"ingestion_service": always_fail_service, "settings": settings}

            # Attempt 1 & 2 schedule retries (max_retries=2); attempt 3 fails terminally.
            with pytest.raises(Retry):
                await ingest_document_task(fail_ctx, doc2_id, job2_id)
            with pytest.raises(Retry):
                await ingest_document_task(fail_ctx, doc2_id, job2_id)

            terminal = await ingest_document_task(fail_ctx, doc2_id, job2_id)
            assert terminal["outcome"] == "FAILED"
            assert terminal["attempts"] == 3

            final_status = client.get(f"/api/v1/documents/{doc2_id}/status").json()
            assert final_status["document_status"] == "FAILED"
            assert final_status["job_status"] == "FAILED"
            assert final_status["attempts"] == 3
            assert final_status["completed_at"] is not None
    finally:
        await redis_pool.flushdb()
        await redis_pool.aclose()


@pytest.mark.integration
async def test_deterministic_pdf_failure_and_deleted_doc_and_stale_recovery(
    integration_db_url: str,
    db_engine: AsyncEngine,
    tmp_path: Path,
) -> None:
    """Encrypted PDFs fail immediately; deleted docs skip cleanly; stale jobs recover."""
    settings = _make_async_settings(integration_db_url, tmp_path)
    assert_isolated_test_redis(settings.redis_url.get_secret_value())
    redis_pool = await create_redis_pool(settings)
    await redis_pool.flushdb()

    try:
        app = create_app(settings=settings)
        locked_pdf = _build_pdf_bytes(["Secret"], password="pw")
        valid_pdf = _build_pdf_bytes(["Normal text for deletion and stale recovery."])
        stale_pdf = _build_pdf_bytes(["Stale job recovery test document."])

        session_factory = async_sessionmaker(
            bind=db_engine, class_=AsyncSession, expire_on_commit=False
        )
        service = IngestionService(
            session_factory=session_factory,
            pipeline=IngestionPipeline(
                parser=PyMuPDFParser(),
                chunker=StructureAwareChunker(chunk_size=500, chunk_overlap=50),
                embedder=SentenceTransformerEmbedder(model=_DeterministicTestEncoder()),
            ),
            settings=settings,
        )

        with TestClient(app, raise_server_exceptions=False) as client:
            # 1. Encrypted PDF fails immediately without retrying.
            enc_resp = client.post(
                "/api/v1/documents/upload",
                files={"file": ("locked.pdf", locked_pdf, "application/pdf")},
            )
            enc_doc_id = enc_resp.json()["document_id"]
            enc_job_id = enc_resp.json()["job_id"]

            enc_res = await service.process_job(
                document_id=UUID(enc_doc_id),
                job_id=UUID(enc_job_id),
            )
            assert enc_res.outcome == ExecutionOutcome.FAILED
            assert enc_res.attempts == 1
            enc_status = client.get(f"/api/v1/documents/{enc_doc_id}/status").json()
            assert enc_status["document_status"] == "FAILED"
            assert enc_status["job_status"] == "FAILED"
            assert enc_status["error_message"] == "PDF is encrypted and cannot be processed."

            # 2. Deleted document skipped safely by worker.
            del_resp = client.post(
                "/api/v1/documents/upload",
                files={"file": ("delete_me.pdf", valid_pdf, "application/pdf")},
            )
            del_doc_id = del_resp.json()["document_id"]
            del_job_id = del_resp.json()["job_id"]
            assert client.delete(f"/api/v1/documents/{del_doc_id}").status_code == 204

            skip_res = await service.process_job(
                document_id=UUID(del_doc_id),
                job_id=UUID(del_job_id),
            )
            assert skip_res.outcome == ExecutionOutcome.SKIPPED_MISSING

            # 3. Stale PROCESSING job is recovered back to QUEUED and re-enqueued.
            stale_resp = client.post(
                "/api/v1/documents/upload",
                files={"file": ("stale.pdf", stale_pdf, "application/pdf")},
            )
            stale_doc_id = stale_resp.json()["document_id"]
            stale_job_id = stale_resp.json()["job_id"]

            stale_started = datetime.now(UTC) - timedelta(seconds=120)
            async with db_engine.begin() as conn:
                await conn.execute(
                    text(
                        """
                        UPDATE documents
                        SET status = :doc_status
                        WHERE id = :did
                        """
                    ),
                    {"doc_status": DocumentStatus.PROCESSING.value, "did": stale_doc_id},
                )
                await conn.execute(
                    text(
                        """
                        UPDATE ingestion_jobs
                        SET status = :job_status, started_at = :started_at, attempts = 1
                        WHERE id = :jid
                        """
                    ),
                    {
                        "job_status": IngestionJobStatus.PROCESSING.value,
                        "started_at": stale_started,
                        "jid": stale_job_id,
                    },
                )

            requeued_count, failed_count = await service.recover_stale_jobs(
                queue=ArqIngestionQueue(redis_pool)
            )
            assert requeued_count == 1
            assert failed_count == 0

            recovered_status = client.get(f"/api/v1/documents/{stale_doc_id}/status").json()
            assert recovered_status["document_status"] == "QUEUED"
            assert recovered_status["job_status"] == "QUEUED"

            final_res = await service.process_job(
                document_id=UUID(stale_doc_id),
                job_id=UUID(stale_job_id),
            )
            assert final_res.outcome == ExecutionOutcome.COMPLETED
            assert final_res.attempts == 2
    finally:
        await redis_pool.flushdb()
        await redis_pool.aclose()


@pytest.mark.integration
async def test_upload_rolls_back_db_and_file_when_enqueue_fails(
    integration_db_url: str,
    db_engine: AsyncEngine,
    tmp_path: Path,
) -> None:
    """If Redis enqueue fails, upload returns 503 and leaves zero DB rows or stored files."""

    class _BrokenQueue:
        async def enqueue_document_ingestion(
            self,
            document_id: UUID,  # noqa: ARG002
            job_id: UUID,  # noqa: ARG002
        ) -> str | None:
            raise ConnectionError("redis unreachable")

    settings = _make_async_settings(integration_db_url, tmp_path)
    app = create_app(settings=settings)
    app.dependency_overrides[get_ingestion_queue] = lambda: _BrokenQueue()

    pdf_bytes = _build_pdf_bytes(["Should roll back cleanly."])
    with TestClient(app, raise_server_exceptions=False) as client:
        resp = client.post(
            "/api/v1/documents/upload",
            files={"file": ("rollback.pdf", pdf_bytes, "application/pdf")},
        )
        assert resp.status_code == 503
        assert resp.json()["error"]["code"] == ErrorCode.QUEUE_UNAVAILABLE

    assert list(settings.storage_dir.glob("*.pdf")) == []
    async with db_engine.connect() as conn:
        doc_count = (await conn.execute(text("SELECT count(*) FROM documents"))).scalar_one()
        job_count = (await conn.execute(text("SELECT count(*) FROM ingestion_jobs"))).scalar_one()
        assert doc_count == 0
        assert job_count == 0
