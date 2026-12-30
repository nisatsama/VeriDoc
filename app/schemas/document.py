"""Pydantic v2 schemas for document management endpoints."""

from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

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
    source_format: str = "pdf"
    title: str | None = None
    author: str | None = None
    language: str | None = None
    category: str | None = None
    category_confidence: float | None = None
    summary: str | None = None
    keywords: list[dict[str, Any]] = Field(default_factory=list)
    entities: list[dict[str, Any]] = Field(default_factory=list)
    structure_metadata: dict[str, Any] = Field(default_factory=dict)
    nlp_metadata: dict[str, Any] = Field(default_factory=dict)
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
