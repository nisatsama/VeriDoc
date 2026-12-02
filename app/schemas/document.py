"""Pydantic v2 schemas for document management endpoints."""

from datetime import datetime
from uuid import UUID

from pydantic import BaseModel, ConfigDict

from app.core.constants import DocumentStatus


class DocumentResponse(BaseModel):
    """Serialized document metadata returned by list and get endpoints."""

    model_config = ConfigDict(from_attributes=True)

    id: UUID
    filename: str
    file_size: int
    content_type: str
    status: DocumentStatus
    page_count: int | None = None
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponse(BaseModel):
    """Response returned upon accepting a PDF upload."""

    document_id: UUID
    job_id: UUID
    filename: str
    checksum: str
    file_size: int
    status: DocumentStatus
    created_at: datetime


class DocumentListResponse(BaseModel):
    """Paginated list of uploaded documents."""

    items: list[DocumentResponse]
    total: int
