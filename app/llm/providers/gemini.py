"""Google Gemini LLM provider backed by the official google-genai SDK."""

import asyncio
import inspect
import json
import logging
import time
from collections.abc import Callable
from typing import Any

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel, SecretStr

from app.core.constants import LLMProviderName
from app.core.exceptions import LLMConfigurationError, LLMProviderError, LLMTimeoutError
from app.core.logging import redact_sensitive_text, request_id_var
from app.llm.provider import LLMRequest, LLMResponse, TokenUsage

logger = logging.getLogger(__name__)

_MAX_ERROR_MESSAGE_CHARS = 500
_MAX_ERROR_DETAILS_CHARS = 1000


def _sanitize_error_text(value: Any, *, max_chars: int) -> str | None:
    """Convert an upstream error field into a redacted, length-bounded string."""
    if value is None:
        return None
    text = value if isinstance(value, str) else json.dumps(value, default=str, ensure_ascii=False)
    cleaned = redact_sensitive_text(text).strip()
    if not cleaned:
        return None
    if len(cleaned) > max_chars:
        return f"{cleaned[:max_chars]}...[truncated]"
    return cleaned


def _extract_safe_genai_error_details(exc: genai_errors.APIError) -> dict[str, Any]:
    """Extract redacted, bounded diagnostic metadata from a google-genai APIError."""
    status_code = getattr(exc, "code", None)
    gemini_status = _sanitize_error_text(getattr(exc, "status", None), max_chars=100)
    gemini_message = _sanitize_error_text(
        getattr(exc, "message", None),
        max_chars=_MAX_ERROR_MESSAGE_CHARS,
    )
    raw_details = getattr(exc, "details", None)
    if isinstance(raw_details, dict) and isinstance(raw_details.get("error"), dict):
        # Log the structured RPC error payload without duplicating raw HTTP wrappers.
        error_payload = raw_details["error"]
        details_source: Any = error_payload.get("details") or {
            k: v
            for k, v in error_payload.items()
            if k in {"code", "status", "message", "errors", "details"}
        }
    else:
        details_source = raw_details
    gemini_details = _sanitize_error_text(details_source, max_chars=_MAX_ERROR_DETAILS_CHARS)

    return {
        "http_status": status_code,
        "gemini_status": gemini_status,
        "gemini_error_message": gemini_message,
        "gemini_error_details": gemini_details,
    }


def _strip_additional_properties(node: Any) -> Any:
    """Recursively remove additionalProperties/additional_properties keys for Gemini."""
    if isinstance(node, dict):
        return {
            key: _strip_additional_properties(value)
            for key, value in node.items()
            if key not in {"additionalProperties", "additional_properties"}
        }
    if isinstance(node, list):
        return [_strip_additional_properties(item) for item in node]
    return node


def _build_gemini_response_schema(response_schema: Any) -> Any:
    """Convert a Pydantic model, dict, or Schema to a Gemini-compatible response_schema.

    google-genai 2.8.0 maps Pydantic `extra="forbid"` (`additionalProperties: false`) to
    `additional_properties=False` inside `Schema`, which Gemini's `responseSchema` API rejects
    with HTTP 400 INVALID_ARGUMENT. Application-side Pydantic validation remains strict.
    """
    if response_schema is None:
        return None
    if isinstance(response_schema, type) and issubclass(response_schema, BaseModel):
        return _strip_additional_properties(response_schema.model_json_schema())
    if isinstance(response_schema, genai_types.Schema):
        return _strip_additional_properties(
            response_schema.model_dump(exclude_none=True, by_alias=True)
        )
    if isinstance(response_schema, dict):
        return _strip_additional_properties(response_schema)
    return response_schema


def _extract_usage_metadata(response: Any, *, model_name: str) -> TokenUsage:
    """Extract normalized token counts safely from google-genai usage_metadata."""
    usage = getattr(response, "usage_metadata", None)
    if usage is None:
        return TokenUsage(model=model_name)

    prompt_tokens = getattr(usage, "prompt_token_count", None)
    completion_tokens = getattr(usage, "candidates_token_count", None)
    total_tokens = getattr(usage, "total_token_count", None)
    return TokenUsage(
        prompt_tokens=int(prompt_tokens) if isinstance(prompt_tokens, int) else None,
        completion_tokens=(int(completion_tokens) if isinstance(completion_tokens, int) else None),
        total_tokens=int(total_tokens) if isinstance(total_tokens, int) else None,
        model=model_name,
    )


def _create_default_genai_client(api_key: str, timeout_seconds: float) -> genai.Client:
    """Create a google-genai client configured with API key and HTTP timeout."""
    timeout_ms = max(1000, int(timeout_seconds * 1000))
    return genai.Client(
        api_key=api_key,
        http_options=genai_types.HttpOptions(timeout=timeout_ms),
    )


class GeminiLLMProvider:
    """Gemini provider wrapping google-genai async generation APIs."""

    def __init__(
        self,
        *,
        api_key: SecretStr,
        model_name: str = "gemini-2.5-flash",
        default_timeout_seconds: float = 30.0,
        client: Any = None,
        client_factory: Callable[[str, float], Any] | None = None,
    ) -> None:
        raw_key = api_key.get_secret_value().strip()
        if not raw_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY must not be empty when initializing GeminiLLMProvider."
            )
        self._api_key = SecretStr(raw_key)
        self._model_name = model_name
        self._default_timeout_seconds = default_timeout_seconds
        self._client = client
        self._owns_client = client is None
        self._client_factory = client_factory or _create_default_genai_client

    def __repr__(self) -> str:
        """Return safe representation that never leaks the API key."""
        return (
            f"GeminiLLMProvider(provider={self.provider_name!r}, "
            f"model={self._model_name!r}, api_key='***')"
        )

    @property
    def provider_name(self) -> str:
        """Return provider identifier."""
        return LLMProviderName.GEMINI.value

    @property
    def model_name(self) -> str:
        """Return configured Gemini model identifier."""
        return self._model_name

    def _get_client(self) -> Any:
        """Return injected or lazily cached google-genai client for connection reuse."""
        if self._client is None:
            self._client = self._client_factory(
                self._api_key.get_secret_value(),
                self._default_timeout_seconds,
            )
        return self._client

    async def aclose(self) -> None:
        """Close the owned google-genai client and release pooled HTTP connections."""
        if not self._owns_client or self._client is None:
            return
        client = self._client
        self._client = None

        aio = getattr(client, "aio", None)
        aio_close = getattr(aio, "aclose", None)
        if callable(aio_close):
            result = aio_close()
            if inspect.isawaitable(result):
                await result
            return

        close_fn = getattr(client, "aclose", None) or getattr(client, "close", None)
        if callable(close_fn):
            result = close_fn()
            if inspect.isawaitable(result):
                await result

    async def generate(self, request: LLMRequest) -> LLMResponse:
        """Call Gemini generate_content asynchronously with strict timeout and error mapping."""
        timeout_seconds = (
            request.timeout_seconds
            if request.timeout_seconds > 0
            else self._default_timeout_seconds
        )
        config = genai_types.GenerateContentConfig(
            system_instruction=request.system_instruction,
            temperature=request.temperature,
            max_output_tokens=request.max_output_tokens,
            response_mime_type="application/json",
            response_schema=_build_gemini_response_schema(request.response_schema),
        )
        client = self._get_client()

        started = time.perf_counter()
        try:
            async with asyncio.timeout(timeout_seconds):
                response = await client.aio.models.generate_content(
                    model=self._model_name,
                    contents=request.user_prompt,
                    config=config,
                )
        except (TimeoutError, httpx.TimeoutException) as exc:
            raise LLMTimeoutError(
                f"Gemini request timed out after {timeout_seconds:.1f}s."
            ) from exc
        except genai_errors.APIError as exc:
            status_code = getattr(exc, "code", None)
            safe_error = _extract_safe_genai_error_details(exc)
            resolved_request_id = request.request_id or request_id_var.get()
            logger.warning(
                "Gemini API request failed",
                extra={
                    "provider": self.provider_name,
                    "model": self._model_name,
                    "request_id": resolved_request_id,
                    **safe_error,
                },
            )
            if status_code in (401, 403):
                raise LLMConfigurationError(
                    "Gemini API authentication failed; verify GEMINI_API_KEY configuration.",
                    details={"status_code": status_code},
                ) from exc
            raise LLMProviderError(
                f"Gemini API request failed (status={status_code}).",
                details={"status_code": status_code},
            ) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError(
                f"Network error while communicating with Gemini API ({type(exc).__name__})."
            ) from exc
        except Exception as exc:
            raise LLMProviderError(
                f"Unexpected Gemini provider failure ({type(exc).__name__})."
            ) from exc

        elapsed_ms = int((time.perf_counter() - started) * 1000)
        raw_text = getattr(response, "text", None)
        if not isinstance(raw_text, str) or not raw_text.strip():
            raise LLMProviderError("Gemini API returned an empty response payload.")

        usage = _extract_usage_metadata(response, model_name=self._model_name)
        return LLMResponse(
            raw_text=raw_text,
            provider=self.provider_name,
            model=self._model_name,
            token_usage=usage,
            latency_ms=elapsed_ms,
        )
