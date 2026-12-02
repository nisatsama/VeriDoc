"""Vendor-agnostic LLM provider abstractions and configuration factory."""

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from pydantic import BaseModel, ConfigDict, Field

from app.core.config import Settings
from app.core.constants import LLMProviderName
from app.core.exceptions import LLMConfigurationError


class TokenUsage(BaseModel):
    """Normalized token usage metrics reported by an LLM provider."""

    model_config = ConfigDict(extra="forbid")

    prompt_tokens: int | None = Field(default=None, ge=0)
    completion_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)
    model: str | None = Field(default=None, max_length=100)


@dataclass(frozen=True, slots=True)
class LLMRequest:
    """Provider-independent generation request payload."""

    system_instruction: str
    user_prompt: str
    temperature: float
    max_output_tokens: int
    timeout_seconds: float
    response_schema: type[BaseModel] | None = None
    request_id: str | None = None


@dataclass(frozen=True, slots=True)
class LLMResponse:
    """Provider-independent generation response payload."""

    raw_text: str
    provider: str
    model: str
    token_usage: TokenUsage
    latency_ms: int | None = None


@runtime_checkable
class LLMProvider(Protocol):
    """Abstract interface implemented by all LLM provider backends."""

    @property
    def provider_name(self) -> str:
        """Stable identifier of the LLM provider backend."""

    @property
    def model_name(self) -> str:
        """Configured model name used for generation."""

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Execute a generation call and return raw text with token metadata."""


def build_llm_provider(settings: Settings) -> LLMProvider:
    """Instantiate the configured LLMProvider without ever falling back silently."""
    if settings.llm_provider == LLMProviderName.MOCK:
        from app.llm.providers.mock import MockLLMProvider

        return MockLLMProvider(model_name=settings.gemini_model)

    if settings.llm_provider == LLMProviderName.GEMINI:
        if settings.gemini_api_key is None:
            raise LLMConfigurationError(
                "GEMINI_API_KEY must be configured when LLM_PROVIDER is set to 'gemini'."
            )
        from app.llm.providers.gemini import GeminiLLMProvider

        return GeminiLLMProvider(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_model,
            default_timeout_seconds=settings.llm_timeout_seconds,
        )

    raise LLMConfigurationError(f"Unsupported LLM provider configured: {settings.llm_provider!r}.")
