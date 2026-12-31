"""Asynchronous document ingestion orchestration service."""

import asyncio
import logging
import tempfile
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Protocol
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.cache import CacheBackendProtocol
from app.core.config import Settings
from app.core.storage import LocalStorageBackend, StorageBackendProtocol
from app.core.constants import ErrorCode
from app.core.exceptions import (
    BadRequestError,
    CorruptedDocumentError,
    CorruptedPDFError,
    DocumentParsingError,
    EmbeddingError,
    EmptyDocumentError,
    EmptyPDFError,
    EncryptedPDFError,
    PDFParsingError,
)
from app.core.security import resolve_safe_storage_path
from app.ingestion.pipeline import IngestionPipeline
from app.repositories.ingestion_repository import (
    ClaimStatus,
    FailureOutcome,
    IngestionJobRepository,
)

logger = logging.getLogger(__name__)


class IngestionQueueProtocol(Protocol):
    """Protocol for enqueueing asynchronous document ingestion jobs."""

    async def enqueue_document_ingestion(self, document_id: UUID, job_id: UUID) -> str | None:
        """Enqueue an ingestion job for background execution."""


class ExecutionOutcome(StrEnum):
    """High-level outcome of executing a single background ingestion job."""

    COMPLETED = "COMPLETED"
    RETRY_SCHEDULED = "RETRY_SCHEDULED"
    FAILED = "FAILED"
    SKIPPED_MISSING = "SKIPPED_MISSING"
    SKIPPED_ALREADY_COMPLETED = "SKIPPED_ALREADY_COMPLETED"
    SKIPPED_ALREADY_PROCESSING = "SKIPPED_ALREADY_PROCESSING"
    SKIPPED_ALREADY_FAILED = "SKIPPED_ALREADY_FAILED"


@dataclass(frozen=True, slots=True)
class IngestionExecutionResult:
    """Structured result returned by IngestionService.process_job."""

    outcome: ExecutionOutcome
    attempts: int = 0
    page_count: int | None = None
    chunk_count: int = 0
    error_message: str | None = None


def classify_and_sanitize_error(exc: Exception) -> tuple[str, bool]:
    """Map an exception to a safe user-facing error message and retryability flag."""
    if isinstance(exc, EncryptedPDFError):
        return "PDF is encrypted and cannot be processed.", False
    if isinstance(exc, EmptyPDFError):
        return "PDF contains no extractable text.", False
    if isinstance(exc, CorruptedPDFError):
        return "PDF file is corrupted or unreadable.", False
    if isinstance(exc, PDFParsingError):
        if exc.code == ErrorCode.PDF_FILE_NOT_FOUND:
            return "Stored PDF file could not be found for ingestion.", False
        return "PDF document could not be parsed.", False
    if isinstance(exc, EmptyDocumentError):
        return "Document contains no extractable text.", False
    if isinstance(exc, CorruptedDocumentError):
        return "Document file is corrupted or unreadable.", False
    if isinstance(exc, DocumentParsingError):
        return "Document could not be parsed.", False
    if isinstance(exc, BadRequestError):
        return "Document ingestion parameters or storage path are invalid.", False
    if isinstance(exc, EmbeddingError):
        return "Failed to generate document embeddings.", True
    if isinstance(exc, SQLAlchemyError):
        return "Database error occurred during document ingestion.", True
    if isinstance(exc, OSError | TimeoutError):
        return f"Transient {type(exc).__name__} occurred during ingestion.", True
    return f"Unexpected {type(exc).__name__} occurred during ingestion.", True


class IngestionService:
    """Executes document ingestion jobs safely with idempotency and retry handling."""

    def __init__(
        self,
        *,
        session_factory: async_sessionmaker[AsyncSession],
        pipeline: IngestionPipeline,
        settings: Settings,
        cache: CacheBackendProtocol | None = None,
        storage: StorageBackendProtocol | None = None,
    ) -> None:
        self._session_factory = session_factory
        self._pipeline = pipeline
        self._settings = settings
        self._cache = cache
        self._storage: StorageBackendProtocol = storage or LocalStorageBackend(
            settings.storage_dir
        )

    async def process_job(
        self,
        *,
        document_id: UUID,
        job_id: UUID,
    ) -> IngestionExecutionResult:
        """Claim and execute a queued or stale ingestion job."""
        async with self._session_factory() as session:
            repo = IngestionJobRepository(
                session,
                embedding_dimension=self._settings.embedding_dimension,
            )
            claim = await repo.claim_job(
                document_id=document_id,
                job_id=job_id,
                stale_timeout_seconds=self._settings.ingestion_stale_timeout_seconds,
            )

        if claim.status == ClaimStatus.MISSING:
            logger.info(
                "Skipping ingestion job for missing document or job",
                extra={"document_id": str(document_id), "job_id": str(job_id)},
            )
            return IngestionExecutionResult(outcome=ExecutionOutcome.SKIPPED_MISSING)

        if claim.status == ClaimStatus.ALREADY_COMPLETED:
            logger.info(
                "Skipping duplicate execution for completed job",
                extra={"document_id": str(document_id), "job_id": str(job_id)},
            )
            return IngestionExecutionResult(
                outcome=ExecutionOutcome.SKIPPED_ALREADY_COMPLETED,
                attempts=claim.attempts,
            )

        if claim.status == ClaimStatus.ALREADY_PROCESSING:
            logger.info(
                "Skipping ingestion job already being processed",
                extra={"document_id": str(document_id), "job_id": str(job_id)},
            )
            return IngestionExecutionResult(
                outcome=ExecutionOutcome.SKIPPED_ALREADY_PROCESSING,
                attempts=claim.attempts,
            )

        if claim.status == ClaimStatus.ALREADY_FAILED:
            logger.info(
                "Skipping execution for terminally failed job",
                extra={"document_id": str(document_id), "job_id": str(job_id)},
            )
            return IngestionExecutionResult(
                outcome=ExecutionOutcome.SKIPPED_ALREADY_FAILED,
                attempts=claim.attempts,
            )

        assert claim.storage_path is not None

        temp_dir: tempfile.TemporaryDirectory[str] | None = None
        try:
            local_path = self._storage.get_local_path_if_available(claim.storage_path)
            if local_path is not None:
                doc_path = resolve_safe_storage_path(self._settings.storage_dir, claim.storage_path)
            else:
                temp_dir = tempfile.TemporaryDirectory(prefix="veridoc_ingest_")
                suffix = Path(claim.storage_path).suffix or ".bin"
                doc_path = Path(temp_dir.name) / f"{document_id}{suffix}"
                await self._storage.download_to_file(claim.storage_path, doc_path)

            pipeline_result = await asyncio.to_thread(
                self._pipeline.run,
                doc_path,
                document_id=document_id,
            )
            async with self._session_factory() as session:
                repo = IngestionJobRepository(
                    session,
                    embedding_dimension=self._settings.embedding_dimension,
                )
                persisted = await repo.complete_job(
                    document_id=document_id,
                    job_id=job_id,
                    page_count=pipeline_result.page_count,
                    chunks=pipeline_result.chunks,
                    embeddings=pipeline_result.embeddings,
                    source_format=pipeline_result.source_format,
                    metadata=pipeline_result.metadata,
                    enrichment=pipeline_result.enrichment,
                    section_count=pipeline_result.section_count,
                    table_count=pipeline_result.table_count,
                    embedding_provider=self._settings.embedding_provider.value,
                    embedding_model=self._settings.active_embedding_model_name,
                )
        except Exception as exc:
            safe_msg, retryable = classify_and_sanitize_error(exc)
            logger.warning(
                "Ingestion job execution failed",
                extra={
                    "document_id": str(document_id),
                    "job_id": str(job_id),
                    "attempts": claim.attempts,
                    "retryable": retryable,
                    "error_type": type(exc).__name__,
                },
            )
            async with self._session_factory() as session:
                repo = IngestionJobRepository(
                    session,
                    embedding_dimension=self._settings.embedding_dimension,
                )
                failure_outcome = await repo.record_failure(
                    document_id=document_id,
                    job_id=job_id,
                    error_message=safe_msg,
                    retryable=retryable,
                    max_retries=self._settings.ingestion_max_retries,
                )

            if failure_outcome == FailureOutcome.MISSING:
                return IngestionExecutionResult(outcome=ExecutionOutcome.SKIPPED_MISSING)
            if failure_outcome == FailureOutcome.RETRY:
                return IngestionExecutionResult(
                    outcome=ExecutionOutcome.RETRY_SCHEDULED,
                    attempts=claim.attempts,
                    error_message=safe_msg,
                )
            return IngestionExecutionResult(
                outcome=ExecutionOutcome.FAILED,
                attempts=claim.attempts,
                error_message=safe_msg,
            )
        finally:
            if temp_dir is not None:
                temp_dir.cleanup()

        if not persisted:
            logger.info(
                "Document deleted while ingestion was in progress; chunks discarded",
                extra={"document_id": str(document_id), "job_id": str(job_id)},
            )
            return IngestionExecutionResult(outcome=ExecutionOutcome.SKIPPED_MISSING)

        if self._cache is not None:
            cache_ns = getattr(claim, "owner_id", None) or "global"
            await self._cache.bump_version(namespace=cache_ns)

        logger.info(
            "Ingestion job completed",
            extra={
                "document_id": str(document_id),
                "job_id": str(job_id),
                "attempts": claim.attempts,
                "page_count": pipeline_result.page_count,
                "chunk_count": len(pipeline_result.chunks),
            },
        )
        return IngestionExecutionResult(
            outcome=ExecutionOutcome.COMPLETED,
            attempts=claim.attempts,
            page_count=pipeline_result.page_count,
            chunk_count=len(pipeline_result.chunks),
        )

    async def recover_stale_jobs(
        self,
        *,
        queue: IngestionQueueProtocol | None = None,
    ) -> tuple[int, int]:
        """Requeue or terminally fail stale PROCESSING jobs."""
        async with self._session_factory() as session:
            repo = IngestionJobRepository(
                session,
                embedding_dimension=self._settings.embedding_dimension,
            )
            requeued, failed_count = await repo.recover_stale_jobs(
                stale_timeout_seconds=self._settings.ingestion_stale_timeout_seconds,
                max_retries=self._settings.ingestion_max_retries,
            )

        if queue is not None:
            for target in requeued:
                try:
                    await queue.enqueue_document_ingestion(target.document_id, target.job_id)
                except Exception as exc:
                    logger.warning(
                        "Failed to re-enqueue recovered stale job",
                        extra={
                            "document_id": str(target.document_id),
                            "job_id": str(target.job_id),
                            "error_type": type(exc).__name__,
                        },
                    )

        return len(requeued), failed_count

    async def recover_pending_jobs(
        self,
        *,
        queue: IngestionQueueProtocol | None = None,
    ) -> tuple[int, int, int]:
        """Recover stale PROCESSING jobs and enqueue leftover QUEUED jobs after restart."""
        requeued_stale, failed_count = await self.recover_stale_jobs(queue=queue)
        queued_count = 0
        if queue is not None:
            async with self._session_factory() as session:
                repo = IngestionJobRepository(
                    session,
                    embedding_dimension=self._settings.embedding_dimension,
                )
                pending = await repo.list_queued_jobs()
            for target in pending:
                try:
                    await queue.enqueue_document_ingestion(target.document_id, target.job_id)
                    queued_count += 1
                except Exception as exc:
                    logger.warning(
                        "Failed to enqueue pending queued job during startup recovery",
                        extra={
                            "document_id": str(target.document_id),
                            "job_id": str(target.job_id),
                            "error_type": type(exc).__name__,
                        },
                    )
        return requeued_stale, queued_count, failed_count
