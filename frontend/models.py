"""Pydantic v2 DTO models matching the VeriDoc FastAPI backend schemas."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


class DocumentStatus(StrEnum):
    """Document processing lifecycle values returned by the API."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class IngestionJobStatus(StrEnum):
    """Ingestion job lifecycle values returned by the API."""

    QUEUED = "QUEUED"
    PROCESSING = "PROCESSING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class AnswerStatus(StrEnum):
    """Answer status returned by POST /api/v1/chat/query."""

    ANSWERED = "ANSWERED"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


TERMINAL_DOCUMENT_STATUSES: frozenset[DocumentStatus] = frozenset(
    {DocumentStatus.COMPLETED, DocumentStatus.FAILED}
)


class HealthChecksModel(BaseModel):
    """Nested service health checks returned by GET /health."""

    model_config = ConfigDict(extra="ignore")

    database: str
    redis: str


class HealthResponseModel(BaseModel):
    """Response payload for GET /health."""

    model_config = ConfigDict(extra="ignore")

    status: str
    checks: HealthChecksModel


class DocumentModel(BaseModel):
    """Single document metadata payload returned by /api/v1/documents."""

    model_config = ConfigDict(extra="ignore")

    id: UUID
    filename: str
    file_size: int
    content_type: str
    status: DocumentStatus
    page_count: int | None = None
    created_at: datetime
    updated_at: datetime


class DocumentUploadResponseModel(BaseModel):
    """Response payload for POST /api/v1/documents/upload."""

    model_config = ConfigDict(extra="ignore")

    document_id: UUID
    job_id: UUID
    filename: str
    checksum: str
    file_size: int
    status: DocumentStatus
    created_at: datetime


class DocumentListResponseModel(BaseModel):
    """Paginated response payload for GET /api/v1/documents."""

    model_config = ConfigDict(extra="ignore")

    items: list[DocumentModel]
    total: int


class DocumentStatusResponseModel(BaseModel):
    """Response payload for GET /api/v1/documents/{document_id}/status."""

    model_config = ConfigDict(extra="ignore")

    document_id: UUID
    document_status: DocumentStatus
    job_id: UUID
    job_status: IngestionJobStatus
    attempts: int
    error_message: str | None = None
    started_at: datetime | None = None
    completed_at: datetime | None = None


class TokenUsageModel(BaseModel):
    """LLM token telemetry returned in chat query metadata."""

    model_config = ConfigDict(extra="ignore")

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    model: str = ""


class VerifiedCitationModel(BaseModel):
    """Deterministically verified citation object returned by the backend."""

    model_config = ConfigDict(extra="ignore")

    document_id: UUID
    filename: str
    chunk_id: UUID
    page_number: int = Field(ge=1)
    quoted_text: str


class EvidenceReferenceModel(BaseModel):
    """Evidence reference item returned by the backend."""

    model_config = ConfigDict(extra="ignore")

    document_id: UUID
    chunk_id: UUID
    filename: str | None = None
    page_number: int | None = None
    quoted_text: str | None = None


class EvidenceChunkModel(BaseModel):
    """Retrieved evidence chunk returned alongside grounded answers."""

    model_config = ConfigDict(extra="ignore")

    chunk_id: UUID
    document_id: UUID
    filename: str
    page_number: int
    chunk_index: int
    content: str
    rrf_score: float


class GenerationMetadataModel(BaseModel):
    """Operational telemetry returned for each Q&A request."""

    model_config = ConfigDict(extra="ignore")

    request_id: str
    provider: str
    model: str
    latency_ms: int = 0
    invalid_citation_count: int = 0
    token_usage: TokenUsageModel = Field(default_factory=TokenUsageModel)
    lexical_hit_count: int = 0
    vector_hit_count: int = 0
    reranked: bool = False


class ChatQueryRequestModel(BaseModel):
    """Request payload for POST /api/v1/chat/query."""

    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[UUID] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_reranker: bool = False


class ChatQueryResponseModel(BaseModel):
    """Response payload for POST /api/v1/chat/query."""

    model_config = ConfigDict(extra="ignore")

    query_id: UUID
    question: str
    status: AnswerStatus
    answer: str
    sufficiency_explanation: str
    abstained: bool
    abstention_reason: str | None = None
    citations: list[VerifiedCitationModel] = Field(default_factory=list)
    evidence_references: list[EvidenceReferenceModel] = Field(default_factory=list)
    evidence: list[EvidenceChunkModel] = Field(default_factory=list)
    metadata: GenerationMetadataModel


class EvaluationRunSummaryModel(BaseModel):
    """Read-only historical evaluation run summary (omits ground-truth answers)."""

    model_config = ConfigDict(extra="ignore")

    run_id: UUID
    dataset_version: str
    status: str
    heartbeat_at: datetime
    created_at: datetime
    completed_at: datetime | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    metrics: dict[str, Any] = Field(default_factory=dict)
    failure_summary: str | None = None


class EvaluationRunListResponseModel(BaseModel):
    """Paginated response payload for GET /api/v1/evaluations/results."""

    model_config = ConfigDict(extra="ignore")

    items: list[EvaluationRunSummaryModel]
    total: int
    limit: int
    offset: int
