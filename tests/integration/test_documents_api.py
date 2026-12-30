"""Integration tests for Document Management API and PostgreSQL persistence."""

import hashlib
import uuid

import pytest
from app.core.config import Settings
from app.core.constants import ErrorCode
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine

SAMPLE_PDF_A = b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog >>\nendobj\n%%EOF\n"
SAMPLE_PDF_B = b"%PDF-1.7\n1 0 obj\n<< /Title (Employee Handbook) >>\nendobj\n%%EOF\n"


@pytest.mark.integration
def test_health_reports_database_ok_against_live_postgres(
    integration_client: TestClient,
) -> None:
    """GET /health returns 200 and ok checks against live PostgreSQL."""
    response = integration_client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "checks": {"database": "ok", "redis": "ok"},
    }


@pytest.mark.integration
async def test_upload_list_get_status_and_delete_lifecycle(
    integration_client: TestClient,
    integration_settings: Settings,
    db_engine: AsyncEngine,
) -> None:
    """Full document lifecycle: upload -> list -> get -> status -> delete -> 404."""
    upload_resp = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("../../hr_policy.pdf", SAMPLE_PDF_A, "application/pdf")},
    )
    assert upload_resp.status_code == 202
    upload_data = upload_resp.json()

    document_id = upload_data["document_id"]
    job_id = upload_data["job_id"]
    assert upload_data["filename"] == "hr_policy.pdf"
    assert upload_data["checksum"] == hashlib.sha256(SAMPLE_PDF_A).hexdigest()
    assert upload_data["file_size"] == len(SAMPLE_PDF_A)
    assert upload_data["status"] == "QUEUED"

    stored_file = integration_settings.storage_dir / f"{document_id}.pdf"
    assert stored_file.exists()
    assert stored_file.read_bytes() == SAMPLE_PDF_A

    list_resp = integration_client.get("/api/v1/documents")
    assert list_resp.status_code == 200
    list_data = list_resp.json()
    assert list_data["total"] == 1
    assert list_data["items"][0]["id"] == document_id
    assert list_data["items"][0]["status"] == "QUEUED"

    filtered_resp = integration_client.get("/api/v1/documents", params={"status": "COMPLETED"})
    assert filtered_resp.status_code == 200
    assert filtered_resp.json() == {"items": [], "total": 0}

    get_resp = integration_client.get(f"/api/v1/documents/{document_id}")
    assert get_resp.status_code == 200
    assert get_resp.json()["filename"] == "hr_policy.pdf"

    status_resp = integration_client.get(f"/api/v1/documents/{document_id}/status")
    assert status_resp.status_code == 200
    assert status_resp.json() == {
        "document_id": document_id,
        "document_status": "QUEUED",
        "job_id": job_id,
        "job_status": "QUEUED",
        "attempts": 0,
        "error_message": None,
        "started_at": None,
        "completed_at": None,
    }

    # Insert a synthetic chunk to confirm ON DELETE CASCADE removes child chunks too.
    dummy_vec = "[" + ",".join(["0.0"] * 384) + "]"
    async with db_engine.begin() as conn:
        await conn.execute(
            text(
                """
                INSERT INTO document_chunks (
                    id, document_id, content, page_number, chunk_index, embedding
                )
                VALUES (:cid, :did, :content, 1, 0, CAST(:emb AS vector))
                """
            ),
            {
                "cid": str(uuid.uuid4()),
                "did": document_id,
                "content": "Sample passage",
                "emb": dummy_vec,
            },
        )

    delete_resp = integration_client.delete(f"/api/v1/documents/{document_id}")
    assert delete_resp.status_code == 204
    assert not stored_file.exists()

    async with db_engine.connect() as conn:
        doc_count = (
            await conn.execute(
                text("SELECT count(*) FROM documents WHERE id = :did"),
                {"did": document_id},
            )
        ).scalar_one()
        chunk_count = (
            await conn.execute(
                text("SELECT count(*) FROM document_chunks WHERE document_id = :did"),
                {"did": document_id},
            )
        ).scalar_one()
        job_count = (
            await conn.execute(
                text("SELECT count(*) FROM ingestion_jobs WHERE document_id = :did"),
                {"did": document_id},
            )
        ).scalar_one()
        assert doc_count == 0
        assert chunk_count == 0
        assert job_count == 0

    after_get = integration_client.get(f"/api/v1/documents/{document_id}")
    assert after_get.status_code == 404
    assert after_get.json()["error"]["code"] == ErrorCode.DOCUMENT_NOT_FOUND


@pytest.mark.integration
def test_duplicate_upload_returns_409_and_allows_reupload_after_delete(
    integration_client: TestClient,
    integration_settings: Settings,
) -> None:
    """Duplicate SHA-256 PDF returns 409 without leaking extra stored files."""
    first = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("policy.pdf", SAMPLE_PDF_B, "application/pdf")},
    )
    assert first.status_code == 202
    first_id = first.json()["document_id"]

    duplicate = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("policy_copy.pdf", SAMPLE_PDF_B, "application/pdf")},
    )
    assert duplicate.status_code == 409
    dup_body = duplicate.json()
    assert dup_body["error"]["code"] == ErrorCode.DUPLICATE_DOCUMENT
    assert dup_body["error"]["details"] == {"existing_document_id": first_id}

    stored_files = list(integration_settings.storage_dir.glob("*.pdf"))
    assert len(stored_files) == 1

    deleted = integration_client.delete(f"/api/v1/documents/{first_id}")
    assert deleted.status_code == 204

    reupload = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("policy_reupload.pdf", SAMPLE_PDF_B, "application/pdf")},
    )
    assert reupload.status_code == 202


@pytest.mark.integration
def test_upload_validation_error_cases(integration_client: TestClient) -> None:
    """Invalid extensions, MIME types, empty files, fake headers, and large files fail cleanly."""
    wrong_ext = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", SAMPLE_PDF_A, "application/pdf")},
    )
    assert wrong_ext.status_code == 400
    assert wrong_ext.json()["error"]["code"] == ErrorCode.INVALID_FILE_TYPE

    wrong_mime = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("doc.pdf", SAMPLE_PDF_A, "text/plain")},
    )
    assert wrong_mime.status_code == 400
    assert wrong_mime.json()["error"]["code"] == ErrorCode.INVALID_FILE_TYPE

    empty_file = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )
    assert empty_file.status_code == 400
    assert empty_file.json()["error"]["code"] == ErrorCode.EMPTY_FILE

    fake_pdf = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("fake.pdf", b"not actually a pdf", "application/pdf")},
    )
    assert fake_pdf.status_code == 400
    assert fake_pdf.json()["error"]["code"] == ErrorCode.INVALID_PDF_HEADER

    oversized_payload = b"%PDF-1.4\n" + (b"0" * (1024 * 1024 + 10))
    too_large = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("huge.pdf", oversized_payload, "application/pdf")},
    )
    assert too_large.status_code == 413
    assert too_large.json()["error"]["code"] == ErrorCode.FILE_TOO_LARGE


@pytest.mark.integration
async def test_updated_at_advances_on_document_update(
    integration_client: TestClient,
    db_engine: AsyncEngine,
) -> None:
    """Updating a document row refreshes updated_at automatically."""
    upload = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("timestamps.pdf", SAMPLE_PDF_A, "application/pdf")},
    )
    assert upload.status_code == 202
    doc_id = upload.json()["document_id"]

    async with db_engine.begin() as conn:
        row_before = (
            await conn.execute(
                text("SELECT created_at, updated_at FROM documents WHERE id = :did"),
                {"did": doc_id},
            )
        ).one()

        await conn.execute(
            text("UPDATE documents SET status = 'COMPLETED', page_count = 3 WHERE id = :did"),
            {"did": doc_id},
        )

        row_after = (
            await conn.execute(
                text("SELECT created_at, updated_at FROM documents WHERE id = :did"),
                {"did": doc_id},
            )
        ).one()

    assert row_after.created_at == row_before.created_at
    assert row_after.updated_at > row_before.updated_at


@pytest.mark.integration
def test_delete_succeeds_even_if_stored_file_already_missing(
    integration_client: TestClient,
    integration_settings: Settings,
) -> None:
    """Deleting a document with a missing physical file still cleans up DB state cleanly."""
    upload = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("orphan.pdf", SAMPLE_PDF_A, "application/pdf")},
    )
    assert upload.status_code == 202
    doc_id = upload.json()["document_id"]

    stored_file = integration_settings.storage_dir / f"{doc_id}.pdf"
    stored_file.unlink()
    assert not stored_file.exists()

    delete_resp = integration_client.delete(f"/api/v1/documents/{doc_id}")
    assert delete_resp.status_code == 204
    assert integration_client.delete(f"/api/v1/documents/{doc_id}").status_code == 404


@pytest.mark.integration
def test_nonexistent_document_endpoints_return_404(integration_client: TestClient) -> None:
    """GET, status, and DELETE return 404 DOCUMENT_NOT_FOUND for unknown UUIDs."""
    missing_id = str(uuid.uuid4())
    for method, url in (
        ("get", f"/api/v1/documents/{missing_id}"),
        ("get", f"/api/v1/documents/{missing_id}/status"),
        ("delete", f"/api/v1/documents/{missing_id}"),
    ):
        resp = getattr(integration_client, method)(url)
        assert resp.status_code == 404
        assert resp.json()["error"]["code"] == ErrorCode.DOCUMENT_NOT_FOUND


@pytest.mark.integration
def test_upload_supports_docx_and_txt_and_rejects_unsupported_ext(
    integration_client: TestClient,
    integration_settings: Settings,
) -> None:
    """Upload endpoint accepts DOCX and TXT alongside PDF and rejects unsupported extensions."""
    docx_payload = b"PK\x03\x04minimal-docx-header"
    docx_resp = integration_client.post(
        "/api/v1/documents/upload",
        files={
            "file": (
                "policy.docx",
                docx_payload,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )
    assert docx_resp.status_code == 202
    docx_id = docx_resp.json()["document_id"]
    assert (integration_settings.storage_dir / f"{docx_id}.docx").exists()

    txt_payload = b"# Notes\n\nPlain text upload verification."
    txt_resp = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("notes.txt", txt_payload, "text/plain")},
    )
    assert txt_resp.status_code == 202
    txt_id = txt_resp.json()["document_id"]
    assert (integration_settings.storage_dir / f"{txt_id}.txt").exists()

    get_txt = integration_client.get(f"/api/v1/documents/{txt_id}")
    assert get_txt.status_code == 200
    assert get_txt.json()["source_format"] == "txt"

    csv_resp = integration_client.post(
        "/api/v1/documents/upload",
        files={"file": ("data.csv", b"a,b\n1,2\n", "text/csv")},
    )
    assert csv_resp.status_code == 400
    assert csv_resp.json()["error"]["code"] == ErrorCode.INVALID_FILE_TYPE
