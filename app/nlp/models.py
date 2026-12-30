"""Pydantic v2 models for modular NLP enrichment outputs."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ExtractedEntity(BaseModel):
    """Named entity extracted from document text with occurrence count."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=255)
    label: str = Field(min_length=1, max_length=64)
    count: int = Field(ge=1)


class Keyphrase(BaseModel):
    """Ranked keyphrase extracted from document text."""

    model_config = ConfigDict(extra="forbid")

    phrase: str = Field(min_length=1, max_length=160)
    score: float = Field(ge=0.0)


class CategoryPrediction(BaseModel):
    """Automatic document categorization result with normalized scores."""

    model_config = ConfigDict(extra="forbid")

    category: str = Field(min_length=1, max_length=64)
    confidence: float = Field(ge=0.0, le=1.0)
    scores: dict[str, float] = Field(default_factory=dict)
    method: str = Field(min_length=1, max_length=64)


class LanguageDetectionResult(BaseModel):
    """Detected document language with ISO 639-1 code and confidence."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(min_length=2, max_length=16)
    confidence: float = Field(ge=0.0, le=1.0)
    method: str = Field(min_length=1, max_length=64)


class DocumentSummary(BaseModel):
    """Extractive summary preserving original document wording and sentence order."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(max_length=4000)
    sentences: list[str] = Field(default_factory=list)
    method: str = Field(min_length=1, max_length=64)


class NLPEnrichmentResult(BaseModel):
    """Aggregated NLP metadata persisted alongside an ingested document."""

    model_config = ConfigDict(extra="forbid")

    language: str = Field(default="unknown", max_length=16)
    language_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    category: str = Field(default="general", max_length=64)
    category_confidence: float = Field(default=0.0, ge=0.0, le=1.0)
    summary: str | None = Field(default=None, max_length=4000)
    keywords: list[Keyphrase] = Field(default_factory=list)
    entities: list[ExtractedEntity] = Field(default_factory=list)
    methods: dict[str, str] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
