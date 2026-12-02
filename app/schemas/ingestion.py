"""Pydantic v2 schemas for ingestion job status endpoints."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel

from app.core.constants import DocumentStatus, IngestionJobStatus


class DocumentStatusResponse(BaseModel):
    """Combined document and latest ingestion job status."""

    document_id: UUID
    document_status: DocumentStatus
    job_id: UUID
    job_status: IngestionJobStatus
    attempts: int
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None
