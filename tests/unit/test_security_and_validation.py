"""Unit tests for CORS policy, header sanitization, input bounds, log safety, and test guards."""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any

import pytest
from app.api.dependencies import get_generation_service, get_llm_provider
from app.api.v1.chat import _resolve_request_id
from app.core.config import Settings
from app.core.constants import AnswerStatus, ErrorCode, LLMProviderName, LogFormat
from app.core.exceptions import EmbeddingError, LLMConfigurationError
from app.core.logging import JsonLogFormatter, configure_logging
from app.llm.providers.gemini import GeminiLLMProvider
from app.llm.providers.mock import MockLLMProvider
from app.main import create_app
from app.retrieval.models import RetrievedChunk
from app.schemas.chat import ChatQueryRequest, ChatQueryResponse, GenerationMetadataResponse
from app.services.generation_service import GenerationService
from app.services.ingestion_service import classify_and_sanitize_error
from app.services.retrieval_service import RetrievalResult
from fastapi import FastAPI
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors
from pydantic import SecretStr

from tests.integration.conftest import (
    assert_isolated_test_database,
    assert_isolated_test_redis,
)


@pytest.mark.unit
def test_cors_headers_allow_configured_origin_and_block_disallowed_origins(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CORSMiddleware allows configured origins without credentials and blocks unknown origins."""

    async def _no_redis(_settings: Any) -> None:
        return None

    monkeypatch.setattr("app.main.create_redis_pool", _no_redis)
    cors_settings = test_settings.model_copy(update={"cors_origins": ["http://localhost:8501"]})
    app = create_app(settings=cors_settings)

    with TestClient(app, raise_server_exceptions=False) as client:
        allowed_preflight = client.options(
            "/health",
            headers={
                "Origin": "http://localhost:8501",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert allowed_preflight.status_code == 200
        assert allowed_preflight.headers.get("access-control-allow-origin") == (
            "http://localhost:8501"
        )
        assert allowed_preflight.headers.get("access-control-allow-credentials") != "true"

        disallowed_preflight = client.options(
            "/health",
            headers={
                "Origin": "https://evil.example",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert disallowed_preflight.status_code == 400
        assert "access-control-allow-origin" not in disallowed_preflight.headers

        disallowed_get = client.get("/health", headers={"Origin": "https://evil.example"})
        assert "access-control-allow-origin" not in disallowed_get.headers


@pytest.mark.unit
def test_request_id_sanitization_rejects_crlf_and_unsafe_headers(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CRLF and malformed X-Request-ID inputs are replaced with safe 32-char hex IDs."""

    async def _no_redis(_settings: Any) -> None:
        return None

    monkeypatch.setattr("app.main.create_redis_pool", _no_redis)
    # Direct resolver checks cover CRLF sequences blocked by strict HTTP client transports.
    for unsafe_val in (
        "req-1\r\nX-Injected: evil",
        "req-1\nSet-Cookie: a=b",
        "bad value;drop=1",
        "<script>alert(1)</script>",
        "x" * 65,
        "   ",
        None,
    ):
        resolved = _resolve_request_id(unsafe_val)
        assert re.fullmatch(r"[0-9a-f]{32}", resolved), f"Unexpected ID for {unsafe_val!r}"

    assert _resolve_request_id("  corr-valid_1.2:3  ") == "corr-valid_1.2:3"

    class _StubGenerationService:
        async def answer_question(
            self,
            payload: ChatQueryRequest,
            *,
            request_id: str | None = None,
        ) -> ChatQueryResponse:
            from app.llm.provider import TokenUsage

            return ChatQueryResponse(
                query_id=uuid.uuid4(),
                question=payload.question,
                status=AnswerStatus.INSUFFICIENT_EVIDENCE,
                answer="Insufficient evidence.",
                sufficiency_explanation="Stubbed check.",
                abstained=True,
                abstention_reason="NO_RETRIEVED_EVIDENCE",
                citations=[],
                evidence_references=[],
                evidence=[],
                metadata=GenerationMetadataResponse(
                    request_id=request_id or "missing",
                    provider="mock",
                    model="mock",
                    latency_ms=1,
                    invalid_citation_count=0,
                    token_usage=TokenUsage(model="mock"),
                    lexical_hit_count=0,
                    vector_hit_count=0,
                    reranked=False,
                ),
            )

    app = create_app(settings=test_settings)
    app.dependency_overrides[get_generation_service] = lambda: _StubGenerationService()

    with TestClient(app, raise_server_exceptions=False) as client:
        valid_resp = client.post(
            "/api/v1/chat/query",
            json={"question": "Test question"},
            headers={"X-Request-ID": "trace_abc-123"},
        )
        assert valid_resp.status_code == 200
        assert valid_resp.headers["X-Request-ID"] == "trace_abc-123"

        unsafe_resp = client.post(
            "/api/v1/chat/query",
            json={"question": "Test question"},
            headers={"X-Request-ID": "bad value;drop=1"},
        )
        assert unsafe_resp.status_code == 200
        assert re.fullmatch(r"[0-9a-f]{32}", unsafe_resp.headers["X-Request-ID"])


@pytest.mark.unit
def test_global_request_id_middleware_applies_to_all_routes_and_errors(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every HTTP response (including non-chat routes and errors) receives X-Request-ID."""

    async def _no_redis(_settings: Any) -> None:
        return None

    monkeypatch.setattr("app.main.create_redis_pool", _no_redis)
    app = create_app(settings=test_settings)

    @app.get("/_test/error-probe")
    async def _boom() -> None:
        raise RuntimeError("boom")

    with TestClient(app, raise_server_exceptions=False) as client:
        gen_resp = client.get("/health")
        assert re.fullmatch(r"[0-9a-f]{32}", gen_resp.headers["X-Request-ID"])

        echo_resp = client.get("/health", headers={"X-Request-ID": "global-trace_01"})
        assert echo_resp.headers["X-Request-ID"] == "global-trace_01"

        unsafe_resp = client.get("/health", headers={"X-Request-ID": "evil;header=1"})
        assert re.fullmatch(r"[0-9a-f]{32}", unsafe_resp.headers["X-Request-ID"])

        err_resp = client.get("/_test/error-probe", headers={"X-Request-ID": "err-trace-99"})
        assert err_resp.status_code == 500
        assert err_resp.headers["X-Request-ID"] == "err-trace-99"

        not_found = client.get("/does-not-exist", headers={"X-Request-ID": "nf-trace-1"})
        assert not_found.status_code == 404
        assert not_found.headers["X-Request-ID"] == "nf-trace-1"


@pytest.mark.unit
def test_chat_query_request_validation_boundaries(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """FastAPI rejects whitespace-only, oversized, out-of-range, and extra fields with 422."""

    async def _no_redis(_settings: Any) -> None:
        return None

    monkeypatch.setattr("app.main.create_redis_pool", _no_redis)
    app = create_app(settings=test_settings)
    app.dependency_overrides[get_llm_provider] = lambda: MockLLMProvider()
    bad_payloads: list[dict[str, Any]] = [
        {"question": "   "},
        {"question": "q" * 2001},
        {"question": "Valid question?", "top_k": 0},
        {"question": "Valid question?", "top_k": 21},
        {"question": "Valid question?", "document_ids": ["not-a-uuid"]},
        {"question": "Valid question?", "unexpected_field": True},
    ]

    with TestClient(app, raise_server_exceptions=False) as client:
        for payload in bad_payloads:
            resp = client.post("/api/v1/chat/query", json=payload)
            assert resp.status_code == 422, f"Expected 422 for {payload!r}, got {resp.status_code}"
            assert resp.json()["error"]["code"] == ErrorCode.VALIDATION_ERROR


@pytest.mark.unit
async def test_secret_and_content_redaction_in_logs_and_errors(
    caplog: pytest.LogCaptureFixture,
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fake API keys, DB passwords, and full sensitive document text must not leak in logs/HTTP."""

    async def _no_redis(_settings: Any) -> None:
        return None

    monkeypatch.setattr("app.main.create_redis_pool", _no_redis)
    fake_api_key = "AIzaFakeSecretKeyForLoggingTest999"
    fake_db_secret = "FakeDbPasswordSecret999"
    sensitive_doc_body = "CONFIDENTIAL_SECRET_CLAUSE_XYZ_DO_NOT_LOG_THIS_BODY"

    configure_logging(log_level="INFO", log_format=LogFormat.JSON)
    caplog.clear()
    caplog.set_level(logging.INFO)

    class _FakeGenAIClient:
        def __init__(self) -> None:
            self.aio = self
            self.models = self

        async def generate_content(self, **_: Any) -> Any:
            raise genai_errors.ClientError(
                401,
                {"error": {"message": f"Invalid key {fake_api_key}"}},
            )

    provider = GeminiLLMProvider(
        api_key=SecretStr(fake_api_key),
        client=_FakeGenAIClient(),
    )
    with pytest.raises(LLMConfigurationError) as auth_exc:
        from app.llm.provider import LLMRequest

        await provider.generate(
            LLMRequest(
                system_instruction="sys",
                user_prompt="user",
                temperature=0.0,
                max_output_tokens=128,
                timeout_seconds=5.0,
            )
        )
    assert fake_api_key not in auth_exc.value.message
    assert fake_api_key not in caplog.text

    sanitized_msg, _ = classify_and_sanitize_error(
        EmbeddingError(f"failed connecting postgresql://veridoc:{fake_db_secret}@postgres:5432/db")
    )
    assert fake_db_secret not in sanitized_msg

    # Verify GenerationService execution does not log retrieved document body or secrets.
    doc_id = uuid.uuid4()
    chunk_id = uuid.uuid4()
    chunk = RetrievedChunk(
        chunk_id=chunk_id,
        document_id=doc_id,
        filename="secret_doc.pdf",
        content=sensitive_doc_body,
        page_number=1,
        chunk_index=0,
        token_count=10,
        rrf_score=0.03,
        vector_score=0.9,
    )

    class _StubRetrieval:
        async def retrieve(self, *args: Any, **kwargs: Any) -> RetrievalResult:
            return RetrievalResult(
                query="What does the policy say?",
                chunks=[chunk],
                lexical_hit_count=1,
                vector_hit_count=1,
            )

    class _NoopCitation:
        async def verify_citations(self, *args: Any, **kwargs: Any) -> Any:
            from app.services.citation_service import CitationVerificationReport, VerifiedCitation

            return CitationVerificationReport(
                verified_citations=(
                    VerifiedCitation(
                        document_id=doc_id,
                        chunk_id=chunk_id,
                        filename="secret_doc.pdf",
                        page_number=1,
                        quoted_text=sensitive_doc_body,
                    ),
                ),
                rejected_citations=(),
                total_submitted=1,
                valid_count=1,
                invalid_count=0,
            )

    class _InMemQueryRepo:
        async def create(self, record: Any) -> Any:
            return record

        async def rollback(self) -> None:
            return None

    secured_settings = test_settings.model_copy(
        update={
            "llm_provider": LLMProviderName.MOCK,
            "gemini_api_key": SecretStr(fake_api_key),
            "database_url": SecretStr(
                f"postgresql+asyncpg://veridoc:{fake_db_secret}@localhost:5434/veridoc_test"
            ),
        }
    )
    gen_service = GenerationService(
        retrieval_service=_StubRetrieval(),
        llm_provider=MockLLMProvider(),
        query_repository=_InMemQueryRepo(),  # type: ignore[arg-type]
        settings=secured_settings,
        citation_service=_NoopCitation(),  # type: ignore[arg-type]
    )
    await gen_service.answer_question(
        ChatQueryRequest(question="What does the policy say?"),
        request_id="req-secret-audit",
    )
    assert fake_api_key not in caplog.text
    assert fake_db_secret not in caplog.text
    assert sensitive_doc_body not in caplog.text

    # Unhandled 500 endpoint hides internal secret strings from HTTP clients and logs.
    probe_app: FastAPI = create_app(settings=secured_settings)

    @probe_app.get("/_test/leak-probe")
    async def _raise_secret() -> None:
        raise RuntimeError(f"Crash leaking password={fake_db_secret} and {fake_api_key}")

    with TestClient(probe_app, raise_server_exceptions=False) as client:
        resp = client.get("/_test/leak-probe")
        assert resp.status_code == 500
        assert fake_db_secret not in resp.text
        assert fake_api_key not in resp.text

    formatter = JsonLogFormatter()
    formatted_logs = "\n".join(formatter.format(rec) for rec in caplog.records)
    assert fake_db_secret not in formatted_logs
    assert fake_api_key not in formatted_logs


@pytest.mark.unit
def test_isolation_guards_reject_non_test_database_and_redis_targets() -> None:
    """Destructive test fixtures refuse non-test Postgres databases and non-15 Redis DBs."""
    ok_db = "postgresql+asyncpg://veridoc:veridoc_dev_password@localhost:5434/veridoc_test"
    assert assert_isolated_test_database(ok_db) == ok_db

    for bad_db in (
        "postgresql+asyncpg://veridoc:veridoc_dev_password@localhost:5434/veridoc",
        "postgresql+asyncpg://veridoc:veridoc_dev_password@localhost:5432/postgres",
        "postgresql+asyncpg://veridoc:veridoc_dev_password@localhost:5434/veridoc_prod",
    ):
        with pytest.raises(RuntimeError, match="veridoc_test"):
            assert_isolated_test_database(bad_db)

    assert assert_isolated_test_redis("redis://localhost:6379/15") == "redis://localhost:6379/15"
    assert assert_isolated_test_redis("rediss://redis:6379/15") == "rediss://redis:6379/15"

    for bad_redis in (
        "redis://localhost:6379/0",
        "redis://localhost:6379/1",
        "redis://localhost:6379",
        "http://localhost:6379/15",
    ):
        with pytest.raises(RuntimeError):
            assert_isolated_test_redis(bad_redis)
