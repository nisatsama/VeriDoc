"""Unit tests for VeriDoc frontend configuration, PDF validation, and API client."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime
from typing import Any

import httpx
import pytest
from frontend.api_client import VeriDocAPIClient
from frontend.components.citation_panel import format_abstention_reason
from frontend.components.status_badge import is_terminal_status, poll_document_until_terminal
from frontend.config import FrontendSettings
from frontend.exceptions import BackendAPIError, BackendConnectionError, FileValidationError
from frontend.formatting import (
    format_file_size,
    format_optional_float,
    has_complete_citation_metadata,
    summarize_document_counts,
)
from frontend.models import (
    ChatQueryRequestModel,
    DocumentModel,
    DocumentStatus,
    IngestionJobStatus,
    VerifiedCitationModel,
)
from frontend.pages.chat import build_chat_request
from frontend.pages.documents import handle_document_upload, handle_pdf_upload
from frontend.validation import DOCX_CONTENT_TYPE, validate_document_upload, validate_pdf_upload
from pydantic import ValidationError

SAMPLE_PDF = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"


def _make_settings(base_url: str = "http://backend.local:8000") -> FrontendSettings:
    return FrontendSettings(
        _env_file=None,  # type: ignore[call-arg]
        backend_base_url=base_url,
        max_upload_size_mb=1,
        status_poll_interval_seconds=1.0,
        status_poll_max_checks=3,
    )


@pytest.mark.unit
def test_frontend_settings_normalize_urls_and_reject_invalid_schemes() -> None:
    """FrontendSettings normalizes trailing slashes and validates HTTP(S) base URLs."""
    settings = FrontendSettings(
        _env_file=None,  # type: ignore[call-arg]
        backend_base_url="http://api:8000/",
        api_v1_prefix="/api/v1/",
    )
    assert settings.backend_base_url == "http://api:8000"
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.api_base_url == "http://api:8000/api/v1"

    with pytest.raises(ValidationError):
        FrontendSettings(_env_file=None, backend_base_url="ftp://api:8000")  # type: ignore[call-arg]


@pytest.mark.unit
def test_validate_pdf_upload_accepts_valid_pdf_and_rejects_invalid_inputs() -> None:
    """PDF validation enforces extension, MIME, non-empty size, max size, and %PDF- header."""
    cleaned = validate_pdf_upload(
        filename="../../policies/leave_policy.pdf",
        content=SAMPLE_PDF,
        max_size_bytes=1024 * 1024,
        content_type="application/pdf",
    )
    assert cleaned == "leave_policy.pdf"

    with pytest.raises(FileValidationError, match="Only .pdf documents"):
        validate_pdf_upload(
            filename="notes.txt",
            content=SAMPLE_PDF,
            max_size_bytes=1024 * 1024,
        )

    with pytest.raises(FileValidationError, match="empty"):
        validate_pdf_upload(
            filename="empty.pdf",
            content=b"",
            max_size_bytes=1024 * 1024,
        )

    with pytest.raises(FileValidationError, match="maximum upload limit"):
        validate_pdf_upload(
            filename="big.pdf",
            content=b"%PDF-" + b"A" * 200,
            max_size_bytes=100,
        )

    with pytest.raises(FileValidationError, match="%PDF-"):
        validate_pdf_upload(
            filename="fake.pdf",
            content=b"NOT_A_PDF_HEADER",
            max_size_bytes=1024 * 1024,
        )


@pytest.mark.unit
def test_validate_and_handle_multiformat_document_upload() -> None:
    """Frontend validation and upload handler accept PDF, DOCX, and TXT safely."""
    name, mime = validate_document_upload(
        filename="../report.docx",
        content=b"PK\x03\x04zip-body",
        max_size_bytes=1024,
        content_type="application/octet-stream",
    )
    assert (name, mime) == ("report.docx", DOCX_CONTENT_TYPE)

    name, mime = validate_document_upload(
        filename="notes.txt",
        content=b"Plain text content",
        max_size_bytes=1024,
        content_type="text/plain",
    )
    assert (name, mime) == ("notes.txt", "text/plain")

    with pytest.raises(FileValidationError) as bad_docx:
        validate_document_upload(
            filename="fake.docx",
            content=b"not-a-zip",
            max_size_bytes=1024,
            content_type=DOCX_CONTENT_TYPE,
        )
    assert bad_docx.value.code == "INVALID_DOCX"

    with pytest.raises(FileValidationError) as bad_txt:
        validate_document_upload(
            filename="bin.txt",
            content=b"abc\x00def",
            max_size_bytes=1024,
            content_type="text/plain",
        )
    assert bad_txt.value.code == "INVALID_TXT"

    with pytest.raises(FileValidationError) as bad_ext:
        validate_document_upload(
            filename="sheet.csv",
            content=b"a,b\n1,2\n",
            max_size_bytes=1024,
            content_type="text/csv",
        )
    assert bad_ext.value.code == "INVALID_FILE_TYPE"

    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        return httpx.Response(
            202,
            json={
                "document_id": str(uuid.uuid4()),
                "job_id": str(uuid.uuid4()),
                "filename": "notes.txt",
                "checksum": "b" * 64,
                "file_size": 18,
                "status": "QUEUED",
                "created_at": "2026-12-30T12:00:00Z",
            },
        )

    client = VeriDocAPIClient(
        settings=_make_settings(),
        transport=httpx.MockTransport(handler),
    )
    uploaded = handle_document_upload(
        client=client,
        filename="notes.txt",
        content=b"Plain text content",
        content_type="text/plain",
    )
    assert uploaded.filename == "notes.txt"
    assert seen == [("POST", "/api/v1/documents/upload")]


@pytest.mark.unit
def test_api_client_success_endpoints_and_degraded_health() -> None:
    """VeriDocAPIClient parses health (200/503), docs, status, chat query, and eval runs."""
    doc_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    chunk_id = str(uuid.uuid4())
    query_id = str(uuid.uuid4())
    run_id = str(uuid.uuid4())
    now = "2026-12-04T12:00:00Z"

    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/health":
            return httpx.Response(
                503,
                json={"status": "degraded", "checks": {"database": "ok", "redis": "error"}},
            )
        if request.url.path == "/api/v1/documents/upload":
            return httpx.Response(
                202,
                json={
                    "document_id": doc_id,
                    "job_id": job_id,
                    "filename": "policy.pdf",
                    "checksum": "a" * 64,
                    "file_size": len(SAMPLE_PDF),
                    "status": "QUEUED",
                    "created_at": now,
                },
            )
        if request.url.path == "/api/v1/documents":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "id": doc_id,
                            "filename": "policy.pdf",
                            "file_size": len(SAMPLE_PDF),
                            "content_type": "application/pdf",
                            "status": "COMPLETED",
                            "page_count": 3,
                            "created_at": now,
                            "updated_at": now,
                        }
                    ],
                    "total": 1,
                },
            )
        if request.url.path == f"/api/v1/documents/{doc_id}":
            if request.method == "DELETE":
                return httpx.Response(204)
            return httpx.Response(
                200,
                json={
                    "id": doc_id,
                    "filename": "policy.pdf",
                    "file_size": len(SAMPLE_PDF),
                    "content_type": "application/pdf",
                    "status": "COMPLETED",
                    "page_count": 3,
                    "created_at": now,
                    "updated_at": now,
                },
            )
        if request.url.path == f"/api/v1/documents/{doc_id}/status":
            return httpx.Response(
                200,
                json={
                    "document_id": doc_id,
                    "document_status": "COMPLETED",
                    "job_id": job_id,
                    "job_status": "COMPLETED",
                    "attempts": 1,
                    "error_message": None,
                    "started_at": now,
                    "completed_at": now,
                },
            )
        if request.url.path == "/api/v1/chat/query":
            body = json.loads(request.content.decode("utf-8"))
            assert body["question"] == "What is the PTO rule?"
            return httpx.Response(
                200,
                json={
                    "query_id": query_id,
                    "question": "What is the PTO rule?",
                    "status": "ANSWERED",
                    "answer": "Employees receive 22 PTO days.",
                    "sufficiency_explanation": "Supported by page 1.",
                    "abstained": False,
                    "abstention_reason": None,
                    "citations": [
                        {
                            "document_id": doc_id,
                            "filename": "policy.pdf",
                            "chunk_id": chunk_id,
                            "page_number": 1,
                            "quoted_text": "22 days of paid time off",
                        }
                    ],
                    "evidence_references": [],
                    "evidence": [
                        {
                            "chunk_id": chunk_id,
                            "document_id": doc_id,
                            "filename": "policy.pdf",
                            "page_number": 1,
                            "chunk_index": 0,
                            "content": "Employees accrue 22 days of paid time off.",
                            "rrf_score": 0.0328,
                        }
                    ],
                    "metadata": {
                        "request_id": "req-1",
                        "provider": "mock",
                        "model": "mock-v1",
                        "latency_ms": 42,
                        "invalid_citation_count": 0,
                        "token_usage": {
                            "prompt_tokens": 50,
                            "completion_tokens": 20,
                            "total_tokens": 70,
                            "model": "mock-v1",
                        },
                        "lexical_hit_count": 1,
                        "vector_hit_count": 1,
                        "reranked": False,
                    },
                },
            )
        if request.url.path == "/api/v1/evaluations/results":
            return httpx.Response(
                200,
                json={
                    "items": [
                        {
                            "run_id": run_id,
                            "dataset_version": "v1",
                            "status": "COMPLETED",
                            "heartbeat_at": now,
                            "created_at": now,
                            "completed_at": now,
                            "config": {"provider": "mock"},
                            "metrics": {"total_cases": 36, "completed_cases": 36},
                            "failure_summary": None,
                        }
                    ],
                    "total": 1,
                    "limit": 20,
                    "offset": 0,
                },
            )
        raise AssertionError(f"Unexpected call: {request.method} {request.url.path}")

    client = VeriDocAPIClient(_make_settings(), transport=httpx.MockTransport(handler))

    health = client.check_health()
    assert health.status == "degraded"
    assert health.checks.redis == "error"

    uploaded = handle_pdf_upload(client=client, filename="policy.pdf", content=SAMPLE_PDF)
    assert uploaded.status == DocumentStatus.QUEUED

    listed = client.list_all_documents()
    assert listed.total == 1
    assert listed.items[0].filename == "policy.pdf"

    doc_meta = client.get_document(doc_id)
    assert doc_meta.page_count == 3

    status_resp = client.get_document_status(doc_id)
    assert status_resp.job_status == IngestionJobStatus.COMPLETED

    chat_resp = client.query_documents(
        ChatQueryRequestModel(question="What is the PTO rule?", document_ids=[uuid.UUID(doc_id)])
    )
    assert not chat_resp.abstained
    assert len(chat_resp.citations) == 1

    eval_resp = client.list_evaluation_runs(dataset_version="v1")
    assert eval_resp.total == 1
    assert eval_resp.items[0].dataset_version == "v1"

    client.delete_document(doc_id)
    assert ("DELETE", f"/api/v1/documents/{doc_id}") in calls


@pytest.mark.unit
def test_api_client_connection_and_http_error_handling() -> None:
    """VeriDocAPIClient maps transport errors and structured 4xx/5xx envelopes cleanly."""

    def connect_fail(_: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Connection refused")

    failing_client = VeriDocAPIClient(_make_settings(), transport=httpx.MockTransport(connect_fail))
    with pytest.raises(BackendConnectionError, match="Could not connect"):
        failing_client.check_health()

    def timeout_fail(_: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Read timed out")

    timeout_client = VeriDocAPIClient(_make_settings(), transport=httpx.MockTransport(timeout_fail))
    with pytest.raises(BackendConnectionError, match="Timed out"):
        timeout_client.list_documents()

    def api_error_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/upload"):
            return httpx.Response(
                409,
                json={
                    "error": {
                        "code": "DUPLICATE_DOCUMENT",
                        "message": "Document already uploaded.",
                        "details": {"document_id": "abc"},
                    }
                },
            )
        return httpx.Response(502, text="Bad Gateway")

    err_client = VeriDocAPIClient(
        _make_settings(), transport=httpx.MockTransport(api_error_handler)
    )
    with pytest.raises(BackendAPIError) as exc_info:
        err_client.upload_document(filename="dup.pdf", content=SAMPLE_PDF)
    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "DUPLICATE_DOCUMENT"

    with pytest.raises(BackendAPIError) as non_json_exc:
        err_client.list_documents()
    assert non_json_exc.value.status_code == 502
    assert non_json_exc.value.code == "HTTP_502"


@pytest.mark.unit
def test_status_polling_stops_on_terminal_state_and_bounds_retries() -> None:
    """poll_document_until_terminal halts at COMPLETED/FAILED or max_checks ceiling."""
    doc_id = str(uuid.uuid4())
    job_id = str(uuid.uuid4())
    states = iter(["QUEUED", "PROCESSING", "COMPLETED", "COMPLETED"])

    def status_handler(_: httpx.Request) -> httpx.Response:
        st_val = next(states)
        return httpx.Response(
            200,
            json={
                "document_id": doc_id,
                "document_status": st_val,
                "job_id": job_id,
                "job_status": st_val,
                "attempts": 1,
                "error_message": None,
                "started_at": "2026-12-04T12:00:00Z",
                "completed_at": "2026-12-04T12:00:05Z" if st_val == "COMPLETED" else None,
            },
        )

    client = VeriDocAPIClient(_make_settings(), transport=httpx.MockTransport(status_handler))
    sleeps: list[float] = []
    final_status, checks = poll_document_until_terminal(
        client,
        doc_id,
        poll_interval_seconds=2.5,
        max_checks=5,
        sleep_fn=sleeps.append,
    )
    assert final_status.document_status == DocumentStatus.COMPLETED
    assert checks == 3
    assert sleeps == [2.5, 2.5]
    assert is_terminal_status("COMPLETED")
    assert is_terminal_status("FAILED")
    assert not is_terminal_status("PROCESSING")

    # Never exceeds max_checks if processing continues indefinitely
    def always_processing(_: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "document_id": doc_id,
                "document_status": "PROCESSING",
                "job_id": job_id,
                "job_status": "PROCESSING",
                "attempts": 1,
            },
        )

    bounded_client = VeriDocAPIClient(
        _make_settings(), transport=httpx.MockTransport(always_processing)
    )
    final_pending, total_checks = poll_document_until_terminal(
        bounded_client,
        doc_id,
        poll_interval_seconds=1.0,
        max_checks=2,
        sleep_fn=lambda _: None,
    )
    assert final_pending.document_status == DocumentStatus.PROCESSING
    assert total_checks == 2


@pytest.mark.unit
def test_formatting_citation_metadata_and_request_builders() -> None:
    """Verify formatting, document counts, citation metadata checks, and request builder."""
    assert format_file_size(512) == "512 B"
    assert format_file_size(2048) == "2.0 KB"
    assert format_optional_float(None) == "Not measured"
    assert format_optional_float(0.85, percentage=True) == "85.0%"
    assert "NO_RETRIEVED_EVIDENCE" in format_abstention_reason("NO_RETRIEVED_EVIDENCE")

    now = datetime.now(UTC)
    docs = [
        DocumentModel(
            id=uuid.uuid4(),
            filename="a.pdf",
            file_size=10,
            content_type="application/pdf",
            status=DocumentStatus.COMPLETED,
            page_count=2,
            created_at=now,
            updated_at=now,
        ),
        DocumentModel(
            id=uuid.uuid4(),
            filename="b.pdf",
            file_size=20,
            content_type="application/pdf",
            status=DocumentStatus.FAILED,
            page_count=None,
            created_at=now,
            updated_at=now,
        ),
    ]
    counts: dict[str, Any] = summarize_document_counts(docs)
    assert counts["total"] == 2
    assert counts["COMPLETED"] == 1
    assert counts["FAILED"] == 1

    valid_citation = VerifiedCitationModel(
        document_id=uuid.uuid4(),
        filename="a.pdf",
        chunk_id=uuid.uuid4(),
        page_number=1,
        quoted_text="Exact evidence quote.",
    )
    assert has_complete_citation_metadata(valid_citation)

    incomplete = VerifiedCitationModel(
        document_id=uuid.uuid4(),
        filename="  ",
        chunk_id=uuid.uuid4(),
        page_number=1,
        quoted_text="  ",
    )
    assert not has_complete_citation_metadata(incomplete)

    doc_uuid = str(uuid.uuid4())
    scoped = build_chat_request(
        question="  Check PTO? ",
        scope_mode="Selected document(s)",
        selected_document_ids=[doc_uuid],
        top_k=5,
        use_reranker=False,
    )
    assert scoped.question == "Check PTO?"
    assert [str(d) for d in scoped.document_ids or []] == [doc_uuid]

    global_req = build_chat_request(
        question="Check all docs",
        scope_mode="All completed documents",
        selected_document_ids=[],
        top_k=4,
        use_reranker=True,
    )
    assert global_req.document_ids is None
    assert global_req.use_reranker is True
