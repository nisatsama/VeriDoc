"""Data access repository for documents and initial ingestion jobs."""

from collections.abc import Sequence
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.constants import DocumentStatus
from app.db.models.document import Document
from app.db.models.ingestion_job import IngestionJob


class DocumentRepository:
    """Encapsulates SQLAlchemy persistence operations for documents."""

    def __init__(self, session: AsyncSession) -> None:
        self._session = session

    async def get_by_id(
        self,
        document_id: UUID,
        *,
        owner_id: str | None = None,
    ) -> Document | None:
        """Fetch a single document by UUID, optionally scoped to owner_id."""
        stmt = select(Document).where(Document.id == document_id)
        if owner_id is not None:
            stmt = stmt.where(Document.owner_id == owner_id)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_ids(
        self,
        document_ids: Sequence[UUID],
        *,
        owner_id: str | None = None,
    ) -> list[Document]:
        """Fetch documents matching any UUID in document_ids, optionally scoped to owner_id."""
        if not document_ids:
            return []
        stmt = select(Document).where(Document.id.in_(list(document_ids)))
        if owner_id is not None:
            stmt = stmt.where(Document.owner_id == owner_id)
        return list((await self._session.execute(stmt)).scalars().all())

    async def count_by_status(
        self,
        status: DocumentStatus,
        *,
        owner_id: str | None = None,
    ) -> int:
        """Count documents currently in the given status, optionally scoped to owner_id."""
        stmt = select(func.count(Document.id)).where(Document.status == status.value)
        if owner_id is not None:
            stmt = stmt.where(Document.owner_id == owner_id)
        return int((await self._session.execute(stmt)).scalar_one())

    async def get_by_checksum(
        self,
        checksum: str,
        *,
        owner_id: str | None = None,
    ) -> Document | None:
        """Fetch a document matching a SHA-256 checksum within the owner scope."""
        stmt = select(Document).where(Document.checksum == checksum)
        if owner_id is not None:
            stmt = stmt.where(Document.owner_id == owner_id)
        else:
            stmt = stmt.where(Document.owner_id.is_(None))
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_documents(
        self,
        *,
        status: DocumentStatus | None = None,
        owner_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[Document], int]:
        """Return paginated documents ordered by creation timestamp descending and total count."""
        filters = []
        if status is not None:
            filters.append(Document.status == status.value)
        if owner_id is not None:
            filters.append(Document.owner_id == owner_id)

        count_stmt = select(func.count(Document.id)).where(*filters)
        total = int((await self._session.execute(count_stmt)).scalar_one())

        items_stmt = (
            select(Document)
            .where(*filters)
            .order_by(Document.created_at.desc(), Document.id.desc())
            .limit(limit)
            .offset(offset)
        )
        rows = list((await self._session.execute(items_stmt)).scalars().all())
        return rows, total

    async def create_with_initial_job(
        self,
        document: Document,
        job: IngestionJob,
    ) -> tuple[Document, IngestionJob]:
        """Persist a new Document and its initial IngestionJob atomically."""
        self._session.add(document)
        self._session.add(job)
        await self._session.commit()
        await self._session.refresh(document)
        await self._session.refresh(job)
        return document, job

    async def get_latest_job(self, document_id: UUID) -> IngestionJob | None:
        """Fetch the most recent ingestion job for a document."""
        stmt = (
            select(IngestionJob)
            .where(IngestionJob.document_id == document_id)
            .order_by(IngestionJob.created_at.desc(), IngestionJob.id.desc())
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def delete_document(self, document: Document) -> None:
        """Delete a document and commit (cascades to chunks and jobs)."""
        await self._session.delete(document)
        await self._session.commit()

    async def rollback(self) -> None:
        """Roll back the active session transaction."""
        await self._session.rollback()

    async def count_embedding_model_mismatches(
        self,
        *,
        expected_provider: str,
        expected_model: str,
    ) -> int:
        """Count COMPLETED documents whose recorded embedding provider/model differs."""
        recorded_provider = Document.nlp_metadata["embedding_provider"].astext
        recorded_model = Document.nlp_metadata["embedding_model"].astext
        stmt = select(func.count(Document.id)).where(
            Document.status == DocumentStatus.COMPLETED.value,
            recorded_provider.is_not(None),
            recorded_model.is_not(None),
            (recorded_provider != expected_provider) | (recorded_model != expected_model),
        )
        return int((await self._session.execute(stmt)).scalar_one() or 0)
