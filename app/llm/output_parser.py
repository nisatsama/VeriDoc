"""Strict Pydantic v2 structured output schemas and JSON parser for LLM responses."""

import json
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from app.core.constants import AnswerStatus
from app.core.exceptions import LLMOutputValidationError


class EvidenceReference(BaseModel):
    """Structured reference linking a generated claim to a retrieved chunk."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    document_id: UUID
    chunk_id: UUID
    filename: str | None = Field(default=None, max_length=255)
    page_number: int | None = Field(default=None, ge=1)
    quoted_text: str | None = Field(default=None, max_length=2000)


class StructuredLLMOutput(BaseModel):
    """Strict schema expected from any grounded LLM provider response."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    status: AnswerStatus
    answer: str = Field(min_length=1, max_length=10000)
    evidence_references: list[EvidenceReference]
    sufficiency_explanation: str = Field(min_length=1, max_length=2000)
    supporting_facts: list[str] | None = Field(default=None)
    contradictions_noted: list[str] | None = Field(default=None)

    @model_validator(mode="after")
    def validate_answer_grounding_structure(self) -> "StructuredLLMOutput":
        """Ensure answered responses provide at least one structured evidence reference."""
        if self.status == AnswerStatus.ANSWERED and not self.evidence_references:
            raise ValueError(
                "Responses with status ANSWERED must include at least one evidence reference."
            )
        return self


class ParsedGenerationResult(BaseModel):
    """Validated structured output paired with provider/model attribution metadata."""

    model_config = ConfigDict(extra="forbid")

    output: StructuredLLMOutput
    provider: str = Field(min_length=1, max_length=50)
    model: str = Field(min_length=1, max_length=100)


def parse_llm_json_output(
    raw_text: str,
    *,
    provider: str,
    model: str,
) -> ParsedGenerationResult:
    """Parse and strictly validate JSON text emitted by an LLM provider."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMOutputValidationError(
            "LLM output was empty; expected a JSON object.",
            details={"reason": "empty_output"},
        )

    try:
        decoded: Any = json.loads(raw_text.strip())
    except json.JSONDecodeError as exc:
        raise LLMOutputValidationError(
            "LLM returned malformed JSON output.",
            details={"reason": "invalid_json", "position": exc.pos},
        ) from exc

    if not isinstance(decoded, dict):
        raise LLMOutputValidationError(
            "LLM JSON output must be a JSON object.",
            details={"reason": "expected_json_object", "actual_type": type(decoded).__name__},
        )

    try:
        structured = StructuredLLMOutput.model_validate(decoded)
    except ValidationError as exc:
        sanitized_errors = [
            {
                "loc": [str(part) for part in err.get("loc", ())],
                "msg": err.get("msg", "Validation failed"),
                "type": err.get("type", "value_error"),
            }
            for err in exc.errors()
        ]
        raise LLMOutputValidationError(
            "LLM structured output failed schema validation.",
            details={"validation_errors": sanitized_errors},
        ) from exc

    return ParsedGenerationResult(
        output=structured,
        provider=provider,
        model=model,
    )
