"""Transactional repository for ingestion job state transitions and chunk persistence."""

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import DocumentStatus, IngestionJobStatus
from app.db.models.chunk import DocumentChunk
from app.db.models.document import Document
from app.db.models.ingestion_job import IngestionJob
from app.ingestion.chunker import DocumentChunkData
from app.ingestion.models import DocumentMetadata
from app.nlp.models import NLPEnrichmentResult


class ClaimStatus(StrEnum):
    """Outcome when attempting to claim an ingestion job for worker execution."""

    CLAIMED = "CLAIMED"
    MISSING = "MISSING"
    ALREADY_COMPLETED = "ALREADY_COMPLETED"
    ALREADY_PROCESSING = "ALREADY_PROCESSING"
    ALREADY_FAILED = "ALREADY_FAILED"


class FailureOutcome(StrEnum):
    """Outcome recorded after an ingestion failure."""

    RETRY = "RETRY"
    TERMINAL = "TERMINAL"
    MISSING = "MISSING"


@dataclass(frozen=True, slots=True)
class ClaimResult:
    """Result of atomically claiming an ingestion job."""

    status: ClaimStatus
    storage_path: str | None = None
    attempts: int = 0
    owner_id: str | None = None


@dataclass(frozen=True, slots=True)
class StaleJobTarget:
    """Identifier pair for a stale job recovered back to QUEUED."""

    document_id: UUID
    job_id: UUID


class IngestionJobRepository:
    """Manages atomic state transitions for documents, ingestion jobs, and chunks."""

    def __init__(self, session: AsyncSession, *, embedding_dimension: int = 384) -> None:
        self._session = session
        self._embedding_dimension = embedding_dimension

    async def claim_job(
        self,
        *,
        document_id: UUID,
        job_id: UUID,
        stale_timeout_seconds: int,
    ) -> ClaimResult:
        """Atomically claim a QUEUED (or stale PROCESSING) job using row-level locks."""
        now = datetime.now(UTC)

        async with self._session.begin():
            job_stmt = select(IngestionJob).where(IngestionJob.id == job_id).with_for_update()
            doc_stmt = select(Document).where(Document.id == document_id).with_for_update()

            job = (await self._session.execute(job_stmt)).scalar_one_or_none()
            doc = (await self._session.execute(doc_stmt)).scalar_one_or_none()

            if job is None or doc is None or job.document_id != doc.id:
                return ClaimResult(status=ClaimStatus.MISSING)

            if (
                job.status == IngestionJobStatus.COMPLETED.value
                or doc.status == DocumentStatus.COMPLETED.value
            ):
                return ClaimResult(status=ClaimStatus.ALREADY_COMPLETED, attempts=job.attempts)

            if job.status == IngestionJobStatus.FAILED.value:
                return ClaimResult(status=ClaimStatus.ALREADY_FAILED, attempts=job.attempts)

            if job.status == IngestionJobStatus.PROCESSING.value:
                is_stale = job.started_at is not None and (
                    (now - job.started_at).total_seconds() >= stale_timeout_seconds
                )
                if not is_stale:
                    return ClaimResult(
                        status=ClaimStatus.ALREADY_PROCESSING,
                        attempts=job.attempts,
                    )

            job.status = IngestionJobStatus.PROCESSING.value
            job.started_at = now
            job.completed_at = None
            job.error_message = None
            job.attempts += 1

            doc.status = DocumentStatus.PROCESSING.value
            storage_path = doc.storage_path
            attempts = job.attempts
            owner_id = doc.owner_id

        return ClaimResult(
            status=ClaimStatus.CLAIMED,
            storage_path=storage_path,
            attempts=attempts,
            owner_id=owner_id,
        )

    async def complete_job(
        self,
        *,
        document_id: UUID,
        job_id: UUID,
        page_count: int,
        chunks: Sequence[DocumentChunkData],
        embeddings: Sequence[Sequence[float]],
        source_format: str | None = None,
        metadata: DocumentMetadata | None = None,
        enrichment: NLPEnrichmentResult | None = None,
        section_count: int = 0,
        table_count: int = 0,
        embedding_provider: str | None = None,
        embedding_model: str | None = None,
    ) -> bool:
        """Atomically replace chunks and transition document and job to COMPLETED."""
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) must match embedding count ({len(embeddings)})."
            )
        for idx, vector in enumerate(embeddings):
            if len(vector) != self._embedding_dimension:
                raise ValueError(
                    f"Embedding at index {idx} has dimension {len(vector)}; "
                    f"expected {self._embedding_dimension}."
                )

        now = datetime.now(UTC)

        async with self._session.begin():
            doc = (
                await self._session.execute(
                    select(Document).where(Document.id == document_id).with_for_update()
                )
            ).scalar_one_or_none()
            job = (
                await self._session.execute(
                    select(IngestionJob).where(IngestionJob.id == job_id).with_for_update()
                )
            ).scalar_one_or_none()

            if doc is None or job is None or job.document_id != doc.id:
                return False

            await self._session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )
            for chunk, vector in zip(chunks, embeddings, strict=True):
                self._session.add(
                    DocumentChunk(
                        document_id=document_id,
                        content=chunk.content,
                        page_number=chunk.page_number,
                        chunk_index=chunk.chunk_index,
                        token_count=chunk.token_count,
                        section_title=chunk.section_title,
                        section_level=chunk.section_level,
                        embedding=[float(x) for x in vector],
                    )
                )

            doc.status = DocumentStatus.COMPLETED.value
            doc.page_count = page_count
            if source_format is not None:
                doc.source_format = source_format
            if metadata is not None:
                doc.title = metadata.title
                doc.author = metadata.author
                doc.structure_metadata = {
                    "section_count": section_count,
                    "table_count": table_count,
                    "subject": metadata.subject,
                    "keywords_raw": list(metadata.keywords_raw),
                    "extra": dict(metadata.extra),
                }
            if enrichment is not None:
                doc.language = enrichment.language
                doc.category = enrichment.category
                doc.category_confidence = enrichment.category_confidence
                doc.summary = enrichment.summary
                doc.keywords = [kp.model_dump() for kp in enrichment.keywords]
                doc.entities = [ent.model_dump() for ent in enrichment.entities]
                doc.nlp_metadata = {
                    "language_confidence": enrichment.language_confidence,
                    "methods": dict(enrichment.methods),
                    "warnings": list(enrichment.warnings),
                }
            if embedding_provider is not None or embedding_model is not None:
                merged_meta = dict(doc.nlp_metadata or {})
                if embedding_provider is not None:
                    merged_meta["embedding_provider"] = embedding_provider
                if embedding_model is not None:
                    merged_meta["embedding_model"] = embedding_model
                doc.nlp_metadata = merged_meta

            job.status = IngestionJobStatus.COMPLETED.value
            job.completed_at = now
            job.error_message = None

        return True

    async def record_failure(
        self,
        *,
        document_id: UUID,
        job_id: UUID,
        error_message: str,
        retryable: bool,
        max_retries: int,
    ) -> FailureOutcome:
        """Clear partial chunks and transition job/document to QUEUED (retry) or FAILED."""
        now = datetime.now(UTC)

        async with self._session.begin():
            doc = (
                await self._session.execute(
                    select(Document).where(Document.id == document_id).with_for_update()
                )
            ).scalar_one_or_none()
            job = (
                await self._session.execute(
                    select(IngestionJob).where(IngestionJob.id == job_id).with_for_update()
                )
            ).scalar_one_or_none()

            await self._session.execute(
                delete(DocumentChunk).where(DocumentChunk.document_id == document_id)
            )

            if doc is None or job is None or job.document_id != doc.id:
                return FailureOutcome.MISSING

            if retryable and job.attempts <= max_retries:
                job.status = IngestionJobStatus.QUEUED.value
                job.error_message = error_message
                job.completed_at = None
                doc.status = DocumentStatus.QUEUED.value
                return FailureOutcome.RETRY

            job.status = IngestionJobStatus.FAILED.value
            job.error_message = error_message
            job.completed_at = now
            doc.status = DocumentStatus.FAILED.value
            return FailureOutcome.TERMINAL

    async def recover_stale_jobs(
        self,
        *,
        stale_timeout_seconds: int,
        max_retries: int,
    ) -> tuple[list[StaleJobTarget], int]:
        """Requeue or fail jobs stuck in PROCESSING longer than stale_timeout_seconds."""
        now = datetime.now(UTC)
        cutoff = now - timedelta(seconds=stale_timeout_seconds)
        requeued: list[StaleJobTarget] = []
        failed_count = 0

        async with self._session.begin():
            stmt = (
                select(IngestionJob)
                .where(
                    IngestionJob.status == IngestionJobStatus.PROCESSING.value,
                    IngestionJob.started_at.is_not(None),
                    IngestionJob.started_at <= cutoff,
                )
                .with_for_update(skip_locked=True)
            )
            stale_jobs = list((await self._session.execute(stmt)).scalars().all())

            for job in stale_jobs:
                doc = (
                    await self._session.execute(
                        select(Document).where(Document.id == job.document_id).with_for_update()
                    )
                ).scalar_one_or_none()

                await self._session.execute(
                    delete(DocumentChunk).where(DocumentChunk.document_id == job.document_id)
                )

                if doc is None:
                    continue

                if job.attempts <= max_retries:
                    job.status = IngestionJobStatus.QUEUED.value
                    job.error_message = "Previous worker run timed out; job re-queued."
                    job.completed_at = None
                    doc.status = DocumentStatus.QUEUED.value
                    requeued.append(StaleJobTarget(document_id=doc.id, job_id=job.id))
                else:
                    job.status = IngestionJobStatus.FAILED.value
                    job.error_message = (
                        "Ingestion timed out after exhausting maximum retry attempts."
                    )
                    job.completed_at = now
                    doc.status = DocumentStatus.FAILED.value
                    failed_count += 1

        return requeued, failed_count

    async def list_queued_jobs(self, *, limit: int = 100) -> list[StaleJobTarget]:
        """Return QUEUED jobs ordered oldest first for durable startup recovery."""
        stmt = (
            select(IngestionJob.document_id, IngestionJob.id)
            .where(IngestionJob.status == IngestionJobStatus.QUEUED.value)
            .order_by(IngestionJob.created_at.asc(), IngestionJob.id.asc())
            .limit(limit)
        )
        rows = (await self._session.execute(stmt)).all()
        return [StaleJobTarget(document_id=row[0], job_id=row[1]) for row in rows]
