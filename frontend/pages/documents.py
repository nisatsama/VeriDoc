"""Document Library page: PDF upload, listing, metadata inspection, and status tracking."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import VeriDocAPIClient
from frontend.exceptions import BackendAPIError, BackendConnectionError, FileValidationError
from frontend.formatting import format_file_size, format_timestamp
from frontend.models import DocumentUploadResponseModel
from frontend.pages import render_backend_error
from frontend.validation import validate_pdf_upload


def handle_pdf_upload(
    *,
    client: VeriDocAPIClient,
    filename: str,
    content: bytes,
    content_type: str | None = "application/pdf",
) -> DocumentUploadResponseModel:
    """Validate a PDF client-side and submit it to POST /api/v1/documents/upload."""
    clean_name = validate_pdf_upload(
        filename=filename,
        content=content,
        max_size_bytes=client.settings.max_upload_size_bytes,
        content_type=content_type,
    )
    return client.upload_document(
        filename=clean_name,
        content=content,
        content_type="application/pdf",
    )


def render_upload_section(client: VeriDocAPIClient) -> None:
    """Render the PDF upload widget and submission feedback."""
    st.subheader("Upload PDF Document")
    st.caption(
        f"Accepted format: `.pdf` up to {client.settings.max_upload_size_mb} MB "
        "(verified for `.pdf` extension and `%PDF-` header)."
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF document",
        type=["pdf"],
        accept_multiple_files=False,
        key="veridoc_pdf_uploader",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        st.caption(f"Selected: `{uploaded_file.name}` — {format_file_size(len(raw_bytes))}")

    submit_clicked = st.button(
        "Submit PDF for Ingestion",
        key="submit_pdf_upload_btn",
        type="primary",
        disabled=uploaded_file is None,
    )

    if submit_clicked and uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        mime_type = getattr(uploaded_file, "type", "application/pdf") or "application/pdf"
        with st.spinner("Validating and uploading PDF to backend..."):
            try:
                upload_result = handle_pdf_upload(
                    client=client,
                    filename=uploaded_file.name,
                    content=raw_bytes,
                    content_type=mime_type,
                )
            except FileValidationError as exc:
                st.error(f"Validation failed ({exc.code}): {exc.message}")
            except (BackendConnectionError, BackendAPIError) as exc:
                render_backend_error(exc, context="Upload rejected by backend")
            else:
                st.session_state["last_uploaded_document_id"] = str(upload_result.document_id)
                st.session_state["selected_document_id"] = str(upload_result.document_id)
                st.success(
                    f"Upload accepted (`{upload_result.status.value}`). "
                    f"Document `{upload_result.filename}` is queued for asynchronous processing."
                )
                st.caption(
                    f"Document ID: `{upload_result.document_id}` · "
                    f"Job ID: `{upload_result.job_id}` · "
                    f"Submitted: {format_timestamp(upload_result.created_at)}"
                )


def render_documents_page(client: VeriDocAPIClient) -> None:
    """Render the Document Library workflow."""
    st.title("Document Library")
    st.caption("Upload PDFs for background ingestion and inspect persisted document status.")
    render_upload_section(client)
