"""Pydantic v2 request and response schemas for grounded Q&A and history endpoints."""

import re
from datetime import datetime
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.constants import AnswerStatus
from app.llm.provider import TokenUsage
from app.retrieval.models import RetrievalMode

_CONVERSATION_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


class ChatQueryRequest(BaseModel):
    """Request body for POST /api/v1/chat/query."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[UUID] | None = Field(default=None)
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_reranker: bool = Field(default=False)
    conversation_id: str | None = Field(default=None, max_length=64)
    retrieval_mode: RetrievalMode | None = Field(default=None)
    categories: list[str] | None = Field(default=None)
    source_formats: list[str] | None = Field(default=None)
    languages: list[str] | None = Field(default=None)
    section_query: str | None = Field(default=None, max_length=200)

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        """Ensure question is not whitespace-only after trimming."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty")
        return stripped

    @field_validator("conversation_id")
    @classmethod
    def validate_conversation_id(cls, value: str | None) -> str | None:
        """Reject unsafe characters in caller-supplied conversation identifiers."""
        if value is None or not value:
            return None
        if not _CONVERSATION_ID_RE.match(value):
            raise ValueError("conversation_id must match ^[A-Za-z0-9._:-]{1,64}$")
        return value


class VerifiedCitationResponse(BaseModel):
    """Deterministically verified citation grounded in persisted database evidence."""

    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    filename: str
    chunk_id: UUID
    page_number: int = Field(ge=1)
    quoted_text: str


class EvidenceReferenceResponse(BaseModel):
    """Verified evidence reference returned alongside grounded answers."""

    model_config = ConfigDict(extra="forbid")

    document_id: UUID
    chunk_id: UUID
    filename: str | None = None
    page_number: int | None = Field(default=None, ge=1)
    quoted_text: str | None = None


class EvidenceChunkResponse(BaseModel):
    """Retrieved evidence chunk returned alongside the generated answer."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: UUID
    document_id: UUID
    filename: str
    page_number: int
    chunk_index: int
    content: str
    rrf_score: float


class GenerationMetadataResponse(BaseModel):
    """Operational telemetry returned for each Q&A request."""

    model_config = ConfigDict(extra="forbid")

    request_id: str
    provider: str
    model: str
    latency_ms: int = Field(ge=0)
    invalid_citation_count: int = Field(default=0, ge=0)
    token_usage: TokenUsage
    lexical_hit_count: int = Field(ge=0)
    vector_hit_count: int = Field(ge=0)
    reranked: bool
    conversation_id: str | None = None
    context_tokens_used: int | None = Field(default=None, ge=0)
    context_chunks_dropped: int = Field(default=0, ge=0)
    history_turns_used: int = Field(default=0, ge=0)
    supporting_facts: list[str] = Field(default_factory=list)
    contradictions_noted: list[str] = Field(default_factory=list)


class ChatQueryResponse(BaseModel):
    """Response payload for POST /api/v1/chat/query."""

    model_config = ConfigDict(extra="forbid")

    query_id: UUID
    question: str
    status: AnswerStatus
    answer: str
    sufficiency_explanation: str
    abstained: bool
    abstention_reason: str | None = None
    citations: list[VerifiedCitationResponse]
    evidence_references: list[EvidenceReferenceResponse]
    evidence: list[EvidenceChunkResponse]
    metadata: GenerationMetadataResponse


class ChatHistoryItemResponse(BaseModel):
    """Serialized historical Q&A turn from query_logs."""

    model_config = ConfigDict(extra="forbid")

    query_id: UUID
    request_id: str
    conversation_id: str | None = None
    question: str
    answer: str
    abstained: bool
    citations: list[dict[str, Any]] = Field(default_factory=list)
    status: str
    provider: str
    model: str
    latency_ms: int = Field(ge=0)
    created_at: datetime


class ChatHistoryListResponse(BaseModel):
    """Paginated response payload for GET /api/v1/chat/history."""

    model_config = ConfigDict(extra="forbid")

    items: list[ChatHistoryItemResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
