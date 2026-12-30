"""Unit tests for Phase 6 security controls: auth, isolation, rate limit, headers, zip safety."""

from __future__ import annotations

import json
import logging
import uuid
from pathlib import Path
from typing import Any
from zipfile import ZIP_DEFLATED, ZipFile

import httpx
import pytest
from app.api.dependencies import get_document_service, get_rate_limiter
from app.core.audit import emit_audit_event
from app.core.auth import authenticate_request, parse_api_key_registry
from app.core.config import Settings
from app.core.constants import DocumentStatus, Environment, ErrorCode, LogFormat
from app.core.exceptions import BadRequestError, DocumentParsingError, UnauthorizedError
from app.core.logging import JsonLogFormatter
from app.core.rate_limit import InMemoryRateLimiter, RedisRateLimiter
from app.core.security import validate_docx_archive_safety
from app.ingestion.docx_parser import DocxParser
from app.ingestion.pdf_parser import PyMuPDFParser
from app.main import create_app
from app.schemas.document import DocumentListResponse, DocumentResponse
from fastapi.testclient import TestClient
from frontend.api_client import VeriDocAPIClient
from frontend.config import FrontendSettings
from pydantic import SecretStr
from redis.exceptions import RedisError


@pytest.mark.unit
def test_api_key_parsing_and_constant_time_auth(test_settings: Settings) -> None:
    """API-key registry parses JSON/CSV formats and authenticates X-API-Key and Bearer tokens."""
    json_cfg = json.dumps({"tenant_a": "secret-alpha-123", "tenant_b": "secret-beta-456"})
    entries = parse_api_key_registry(json_cfg)
    assert len(entries) == 2
    assert entries[0][0] == "tenant_a"
    assert "secret-alpha-123" not in entries[0][1]

    csv_entries = parse_api_key_registry("team1:key-one, key-two")
    assert csv_entries[0][0] == "team1"
    assert csv_entries[1][0].startswith("key_")

    disabled = test_settings.model_copy(update={"auth_enabled": False})
    anon = authenticate_request(disabled, x_api_key=None, authorization=None)
    assert anon.owner_id is None
    assert anon.namespace == "global"

    enabled = test_settings.model_copy(
        update={
            "auth_enabled": True,
            "auth_api_keys": SecretStr("tenant_a:alpha-key-999,tenant_b:beta-key-888"),
        }
    )
    principal_a = authenticate_request(enabled, x_api_key="alpha-key-999", authorization=None)
    assert principal_a.namespace == "tenant_a"
    assert principal_a.owner_id == "tenant_a"

    principal_b = authenticate_request(
        enabled,
        x_api_key=None,
        authorization="Bearer beta-key-888",
    )
    assert principal_b.namespace == "tenant_b"

    with pytest.raises(UnauthorizedError):
        authenticate_request(enabled, x_api_key=None, authorization=None)
    with pytest.raises(UnauthorizedError):
        authenticate_request(enabled, x_api_key="wrong-key", authorization=None)

    empty_enabled = test_settings.model_copy(update={"auth_enabled": True, "auth_api_keys": None})
    with pytest.raises(UnauthorizedError):
        authenticate_request(empty_enabled, x_api_key="anything", authorization=None)


@pytest.mark.unit
def test_api_auth_tenant_scoping_and_unauthenticated_health(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """When AUTH_ENABLED=true, /health stays open while /api/v1 enforces keys and owner_id."""

    async def _no_redis(_settings: Any) -> None:
        return None

    monkeypatch.setattr("app.main.create_redis_pool", _no_redis)

    seen_owners: list[str | None] = []

    class _StubDocService:
        async def list_documents(
            self,
            *,
            status: DocumentStatus | None = None,
            owner_id: str | None = None,
            limit: int = 50,
            offset: int = 0,
        ) -> DocumentListResponse:
            seen_owners.append(owner_id)
            return DocumentListResponse(items=[], total=0)

        async def get_document(
            self,
            document_id: uuid.UUID,
            *,
            owner_id: str | None = None,
        ) -> DocumentResponse:
            seen_owners.append(owner_id)
            raise AssertionError("Not expected")

    secured = test_settings.model_copy(
        update={
            "auth_enabled": True,
            "auth_api_keys": SecretStr("acme:key-acme-1,globex:key-globex-2"),
        }
    )
    app = create_app(settings=secured)
    app.dependency_overrides[get_document_service] = lambda: _StubDocService()

    with TestClient(app, raise_server_exceptions=False) as client:
        health = client.get("/health")
        assert health.status_code in (200, 503)
        assert health.headers["X-Content-Type-Options"] == "nosniff"
        assert health.headers["X-Frame-Options"] == "DENY"
        assert health.headers["Referrer-Policy"] == "no-referrer"

        unauth = client.get("/api/v1/documents")
        assert unauth.status_code == 401
        assert unauth.headers.get("WWW-Authenticate") == "Bearer"
        assert unauth.headers["Cache-Control"] == "no-store"
        assert unauth.json()["error"]["code"] == ErrorCode.UNAUTHORIZED

        bad_key = client.get("/api/v1/documents", headers={"X-API-Key": "invalid"})
        assert bad_key.status_code == 401

        ok_a = client.get("/api/v1/documents", headers={"X-API-Key": "key-acme-1"})
        assert ok_a.status_code == 200
        ok_b = client.get(
            "/api/v1/documents",
            headers={"Authorization": "Bearer key-globex-2"},
        )
        assert ok_b.status_code == 200
        assert seen_owners == ["acme", "globex"]


@pytest.mark.unit
def test_api_rate_limiting_returns_429_with_retry_after(
    test_settings: Settings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rate limiter blocks requests over quota with 429 and Retry-After header."""

    async def _no_redis(_settings: Any) -> None:
        return None

    monkeypatch.setattr("app.main.create_redis_pool", _no_redis)

    class _StubDocService:
        async def list_documents(self, **_: Any) -> DocumentListResponse:
            return DocumentListResponse(items=[], total=0)

    limiter = InMemoryRateLimiter()
    rl_settings = test_settings.model_copy(
        update={
            "rate_limit_enabled": True,
            "rate_limit_requests_per_minute": 2,
        }
    )
    app = create_app(settings=rl_settings)
    app.dependency_overrides[get_document_service] = lambda: _StubDocService()
    app.dependency_overrides[get_rate_limiter] = lambda: limiter

    with TestClient(app, raise_server_exceptions=False) as client:
        assert client.get("/api/v1/documents").status_code == 200
        assert client.get("/api/v1/documents").status_code == 200
        blocked = client.get("/api/v1/documents")
        assert blocked.status_code == 429
        assert blocked.json()["error"]["code"] == ErrorCode.RATE_LIMITED
        assert int(blocked.headers["Retry-After"]) >= 1


@pytest.mark.unit
async def test_redis_rate_limiter_fail_open_and_fail_closed() -> None:
    """RedisRateLimiter honors fail_open setting when Redis raises RedisError."""

    class _FailingRedis:
        async def incr(self, key: str) -> int:
            raise RedisError("connection lost")

        async def expire(self, key: str, ttl: int) -> None:
            raise RedisError("connection lost")

    open_limiter = RedisRateLimiter(_FailingRedis(), fail_open=True)
    res_open = await open_limiter.check(bucket="api", subject="ip:1.2.3.4", limit=10)
    assert res_open.allowed is True

    closed_limiter = RedisRateLimiter(_FailingRedis(), fail_open=False)
    res_closed = await closed_limiter.check(bucket="api", subject="ip:1.2.3.4", limit=10)
    assert res_closed.allowed is False
    assert res_closed.remaining == 0


@pytest.mark.unit
def test_docx_archive_safety_guards_block_zip_bomb_and_zip_slip(tmp_path: Path) -> None:
    """DOCX safety validator blocks excessive compression ratio, entries, and '..' paths."""
    slip_docx = tmp_path / "slip.docx"
    with ZipFile(slip_docx, "w") as zf:
        zf.writestr("../evil.xml", "<root/>")

    with pytest.raises(BadRequestError) as slip_exc:
        validate_docx_archive_safety(slip_docx)
    assert slip_exc.value.code == ErrorCode.UNSAFE_FILE

    bomb_docx = tmp_path / "bomb.docx"
    with ZipFile(bomb_docx, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", "A" * 200_000)

    parser = DocxParser(max_compression_ratio=10)
    with pytest.raises(DocumentParsingError) as bomb_exc:
        parser.parse(bomb_docx)
    assert bomb_exc.value.code == ErrorCode.UNSAFE_FILE

    too_many_docx = tmp_path / "many.docx"
    with ZipFile(too_many_docx, "w") as zf:
        for idx in range(5):
            zf.writestr(f"entry_{idx}.xml", "<x/>")

    with pytest.raises(BadRequestError) as entries_exc:
        validate_docx_archive_safety(too_many_docx, max_entries=3)
    assert entries_exc.value.code == ErrorCode.UNSAFE_FILE


@pytest.mark.unit
def test_pdf_parser_enforces_max_pages_limit(tmp_path: Path) -> None:
    """PyMuPDFParser rejects PDFs exceeding max_pages with UNSAFE_FILE error code."""
    import fitz

    pdf_path = tmp_path / "many_pages.pdf"
    doc = fitz.open()
    for i in range(4):
        page = doc.new_page()
        page.insert_text((72, 72), f"Page {i + 1}")
    doc.save(pdf_path)
    doc.close()

    parser = PyMuPDFParser(max_pages=2)
    with pytest.raises(Exception) as exc_info:
        parser.parse(pdf_path)
    assert getattr(exc_info.value, "code", None) == ErrorCode.UNSAFE_FILE


@pytest.mark.unit
def test_audit_logging_and_production_posture_warnings(
    caplog: pytest.LogCaptureFixture,
    test_settings: Settings,
) -> None:
    """Audit events redact secrets, and production settings flag relaxed defaults."""
    caplog.set_level(logging.INFO, logger="veridoc.audit")
    emit_audit_event(
        "auth.authenticate",
        outcome="denied",
        enabled=True,
        request_id="req-audit-1",
        actor="anonymous",
        details={"note": "api_key=super-secret-value-12345"},
    )
    formatter = JsonLogFormatter()
    formatted = "\n".join(formatter.format(rec) for rec in caplog.records)
    assert "super-secret-value-12345" not in formatted
    assert "security_audit_event" in formatted

    prod_relaxed = test_settings.model_copy(
        update={
            "app_env": Environment.PRODUCTION,
            "auth_enabled": False,
            "rate_limit_enabled": False,
            "cors_origins": ["*"],
            "log_format": LogFormat.JSON,
        }
    )
    warnings = prod_relaxed.security_posture_warnings()
    assert len(warnings) >= 3


@pytest.mark.unit
def test_frontend_api_client_forwards_optional_api_key() -> None:
    """VeriDocAPIClient attaches X-API-Key header only when VERIDOC_API_KEY is configured."""
    captured_headers: list[str | None] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        captured_headers.append(request.headers.get("X-API-Key"))
        return httpx.Response(200, json={"items": [], "total": 0})

    transport = httpx.MockTransport(_handler)
    client_with_key = VeriDocAPIClient(
        settings=FrontendSettings(_env_file=None, veridoc_api_key=SecretStr("fe-secret-1")),  # type: ignore[call-arg]
        transport=transport,
    )
    client_with_key.list_documents()

    client_without_key = VeriDocAPIClient(
        settings=FrontendSettings(_env_file=None, veridoc_api_key=None),  # type: ignore[call-arg]
        transport=transport,
    )
    client_without_key.list_documents()

    assert captured_headers == ["fe-secret-1", None]
