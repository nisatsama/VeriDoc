"""Pydantic v2 request and response schemas for grounded Q&A endpoints."""

from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.core.constants import AnswerStatus
from app.llm.provider import TokenUsage


class ChatQueryRequest(BaseModel):
    """Request body for POST /api/v1/chat/query."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    question: str = Field(min_length=1, max_length=2000)
    document_ids: list[UUID] | None = Field(default=None)
    top_k: int | None = Field(default=None, ge=1, le=20)
    use_reranker: bool = Field(default=False)

    @field_validator("question")
    @classmethod
    def validate_non_empty_question(cls, value: str) -> str:
        """Ensure question is not whitespace-only after trimming."""
        stripped = value.strip()
        if not stripped:
            raise ValueError("question must not be empty")
        return stripped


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
