"""Deterministic mock LLM provider for offline tests and isolated development."""

import json
import re
from collections.abc import Callable
from typing import Any

from app.core.constants import AnswerStatus, LLMProviderName
from app.llm.provider import LLMRequest, LLMResponse, TokenUsage

_CHUNK_ATTR_RE = re.compile(
    r'<untrusted_document_chunk\s+index="\d+"\s+'
    r'document_id="([^"]+)"\s+'
    r'chunk_id="([^"]+)"\s+'
    r'filename="([^"]+)"\s+'
    r'page_number="(\d+)"[^>]*>\n(.*?)\n</untrusted_document_chunk>',
    re.DOTALL,
)


def _default_grounded_response(request: LLMRequest) -> str:
    """Build a deterministic structured JSON response referencing retrieved chunk metadata."""
    matches = _CHUNK_ATTR_RE.findall(request.user_prompt)
    if not matches:
        payload: dict[str, Any] = {
            "status": AnswerStatus.INSUFFICIENT_EVIDENCE.value,
            "answer": ("Insufficient evidence in the retrieved documents to answer the question."),
            "evidence_references": [],
            "sufficiency_explanation": "No relevant document chunks were retrieved.",
        }
        return json.dumps(payload)

    doc_id, chunk_id, filename, page_str, content = matches[0]
    snippet = content.strip().splitlines()[0][:240] if content.strip() else ""
    payload = {
        "status": AnswerStatus.ANSWERED.value,
        "answer": f"Based on the retrieved document evidence: {snippet}",
        "evidence_references": [
            {
                "document_id": doc_id,
                "chunk_id": chunk_id,
                "filename": filename,
                "page_number": int(page_str),
                "quoted_text": snippet or None,
            }
        ],
        "sufficiency_explanation": (
            f"Found {len(matches)} supporting passage(s) directly addressing the query."
        ),
    }
    return json.dumps(payload)


class MockLLMProvider:
    """Deterministic mock LLM provider supporting canned outputs, callbacks, and errors."""

    def __init__(
        self,
        *,
        model_name: str = "mock-gemini-2.5-flash",
        responses: list[str | BaseException] | None = None,
        response_builder: Callable[[LLMRequest], str] | None = None,
        prompt_tokens: int = 120,
        completion_tokens: int = 45,
    ) -> None:
        self._model_name = model_name
        self._responses: list[str | BaseException] = list(responses) if responses else []
        self._response_builder = response_builder or _default_grounded_response
        self._prompt_tokens = prompt_tokens
        self._completion_tokens = completion_tokens
        self.requests: list[LLMRequest] = []

    @property
    def provider_name(self) -> str:
        """Return mock provider identifier."""
        return LLMProviderName.MOCK.value

    @property
    def model_name(self) -> str:
        """Return configured model label."""
        return self._model_name

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Return canned/generated mock JSON or raise configured exception."""
        self.requests.append(request)

        if self._responses:
            next_item = self._responses.pop(0)
            if isinstance(next_item, BaseException):
                raise next_item
            raw_text = next_item
        else:
            raw_text = self._response_builder(request)

        return LLMResponse(
            raw_text=raw_text,
            provider=self.provider_name,
            model=self._model_name,
            token_usage=TokenUsage(
                prompt_tokens=self._prompt_tokens,
                completion_tokens=self._completion_tokens,
                total_tokens=self._prompt_tokens + self._completion_tokens,
                model=self._model_name,
            ),
            latency_ms=1,
        )
