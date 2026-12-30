"""Document Library page: PDF upload, listing, metadata inspection, and status tracking."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import VeriDocAPIClient
from frontend.components.status_badge import (
    is_terminal_status,
    poll_document_until_terminal,
    render_status_banner,
)
from frontend.exceptions import BackendAPIError, BackendConnectionError, FileValidationError
from frontend.formatting import (
    format_file_size,
    format_timestamp,
    get_status_label_and_tone,
)
from frontend.models import (
    DocumentModel,
    DocumentStatus,
    DocumentStatusResponseModel,
    DocumentUploadResponseModel,
)
from frontend.pages import render_backend_error
from frontend.validation import validate_document_upload, validate_pdf_upload


def handle_document_upload(
    *,
    client: VeriDocAPIClient,
    filename: str,
    content: bytes,
    content_type: str | None = None,
) -> DocumentUploadResponseModel:
    """Validate a PDF, DOCX, or TXT file client-side and upload to backend."""
    clean_name, canonical_mime = validate_document_upload(
        filename=filename,
        content=content,
        max_size_bytes=client.settings.max_upload_size_bytes,
        content_type=content_type,
    )
    return client.upload_document(
        filename=clean_name,
        content=content,
        content_type=canonical_mime,
    )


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
    """Render the multi-format document upload widget and submission feedback."""
    st.subheader("Upload Document")
    st.caption(
        f"Accepted formats: `.pdf`, `.docx`, `.txt` up to {client.settings.max_upload_size_mb} MB."
    )

    uploaded_file = st.file_uploader(
        "Choose a PDF, DOCX, or TXT document",
        type=["pdf", "docx", "txt"],
        accept_multiple_files=False,
        key="veridoc_pdf_uploader",
    )

    if uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        st.caption(f"Selected: `{uploaded_file.name}` — {format_file_size(len(raw_bytes))}")

    submit_clicked = st.button(
        "Submit Document for Ingestion",
        key="submit_pdf_upload_btn",
        type="primary",
        disabled=uploaded_file is None,
    )

    if submit_clicked and uploaded_file is not None:
        raw_bytes = uploaded_file.getvalue()
        mime_type = getattr(uploaded_file, "type", None) or None
        with st.spinner("Validating and uploading document to backend..."):
            try:
                upload_result = handle_document_upload(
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


def _format_document_option(doc: DocumentModel) -> str:
    label, _ = get_status_label_and_tone(doc.status.value)
    return f"{doc.filename} [{label}] ({str(doc.id)[:8]})"


def render_document_library_section(client: VeriDocAPIClient) -> None:
    """Render document listing, status filtering, detail inspection, and deletion."""
    st.subheader("Uploaded Documents")

    filter_col, refresh_col = st.columns([3, 1])
    with filter_col:
        status_choice = st.selectbox(
            "Filter by status",
            options=["ALL", *[status.value for status in DocumentStatus]],
            key="doc_library_status_filter",
        )
    with refresh_col:
        st.write("")
        st.write("")
        if st.button("Refresh Library", key="doc_library_refresh_btn", use_container_width=True):
            st.rerun()

    status_filter = None if status_choice == "ALL" else DocumentStatus(status_choice)

    with st.spinner("Loading documents..."):
        try:
            doc_list = client.list_all_documents(status=status_filter)
        except (BackendConnectionError, BackendAPIError) as exc:
            render_backend_error(exc, context="Could not load documents")
            return

    if not doc_list.items:
        if status_filter is None:
            st.info("No documents uploaded yet. Upload a PDF above to begin.")
        else:
            st.info(f"No documents currently match status `{status_filter.value}`.")
        return

    st.caption(f"Showing {len(doc_list.items)} of {doc_list.total} document(s).")
    table_rows = []
    for doc in doc_list.items:
        label, _ = get_status_label_and_tone(doc.status.value)
        table_rows.append(
            {
                "Filename": doc.filename,
                "Status": label,
                "Pages": doc.page_count if doc.page_count is not None else "—",
                "Size": format_file_size(doc.file_size),
                "Uploaded": format_timestamp(doc.created_at),
                "Document ID": str(doc.id),
            }
        )
    st.dataframe(table_rows, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Document Details")
    doc_ids = [str(doc.id) for doc in doc_list.items]
    doc_by_id = {str(doc.id): doc for doc in doc_list.items}

    default_id = st.session_state.get("selected_document_id")
    default_index = doc_ids.index(default_id) if default_id in doc_ids else 0

    selected_id = st.selectbox(
        "Select a document to inspect",
        options=doc_ids,
        index=default_index,
        format_func=lambda doc_id: _format_document_option(doc_by_id[doc_id]),
        key="doc_details_selector",
    )
    st.session_state["selected_document_id"] = selected_id

    selected_doc = doc_by_id[selected_id]
    try:
        selected_doc = client.get_document(selected_id)
    except (BackendConnectionError, BackendAPIError) as exc:
        render_backend_error(exc, context="Failed to refresh document metadata")

    doc_status_detail: DocumentStatusResponseModel | None = None
    try:
        doc_status_detail = client.get_document_status(selected_id)
    except (BackendConnectionError, BackendAPIError) as exc:
        render_backend_error(exc, context="Failed to fetch ingestion status")

    label, tone = get_status_label_and_tone(selected_doc.status.value)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Status", label)
    c2.metric("Pages", selected_doc.page_count if selected_doc.page_count is not None else "—")
    c3.metric("File Size", format_file_size(selected_doc.file_size))
    c4.metric(
        "Ingestion Attempts",
        doc_status_detail.attempts if doc_status_detail is not None else "—",
    )

    st.markdown(f"**Document ID:** `{selected_doc.id}`")
    st.markdown(f"**Filename:** `{selected_doc.filename}`")
    st.markdown(f"**Uploaded:** {format_timestamp(selected_doc.created_at)}")
    st.markdown(f"**Last Updated:** {format_timestamp(selected_doc.updated_at)}")

    if doc_status_detail is not None:
        render_status_banner(doc_status_detail)
        if not is_terminal_status(doc_status_detail.document_status):
            track_col1, track_col2 = st.columns([1, 1])
            with track_col1:
                if st.button(
                    "Refresh Status",
                    key=f"refresh_status_btn_{selected_doc.id}",
                    use_container_width=True,
                ):
                    st.rerun()
            with track_col2:
                if st.button(
                    "Wait for Processing Completion",
                    key=f"track_status_btn_{selected_doc.id}",
                    type="primary",
                    use_container_width=True,
                ):
                    placeholder = st.empty()

                    def _show_progress(status_obj: DocumentStatusResponseModel, step: int) -> None:
                        placeholder.info(
                            f"Check {step}/{client.settings.status_poll_max_checks}: "
                            f"`{status_obj.document_status.value}` "
                            f"(job `{status_obj.job_status.value}`)"
                        )

                    try:
                        final_status, _ = poll_document_until_terminal(
                            client,
                            str(selected_doc.id),
                            poll_interval_seconds=client.settings.status_poll_interval_seconds,
                            max_checks=client.settings.status_poll_max_checks,
                            on_update=_show_progress,
                        )
                    except (BackendConnectionError, BackendAPIError) as exc:
                        render_backend_error(exc, context="Status polling interrupted")
                    else:
                        if not is_terminal_status(final_status.document_status):
                            st.warning(
                                "Processing is still in progress after bounded wait. "
                                "Use Refresh Status to check again."
                            )
                        else:
                            st.rerun()
    elif tone == "error":
        st.error("Document ingestion failed.")

    with st.expander("Danger Zone — Delete Document"):
        confirm_delete = st.checkbox(
            f"Confirm permanent deletion of `{selected_doc.filename}`",
            key=f"confirm_delete_{selected_doc.id}",
        )
        if st.button(
            "Delete Document",
            key=f"delete_doc_btn_{selected_doc.id}",
            disabled=not confirm_delete,
        ):
            try:
                client.delete_document(selected_doc.id)
            except (BackendConnectionError, BackendAPIError) as exc:
                render_backend_error(exc, context="Document deletion failed")
            else:
                if st.session_state.get("selected_document_id") == str(selected_doc.id):
                    st.session_state.pop("selected_document_id", None)
                st.success(f"Deleted `{selected_doc.filename}`.")
                st.rerun()


def render_documents_page(client: VeriDocAPIClient) -> None:
    """Render the Document Library workflow."""
    st.title("Document Library")
    st.caption("Upload PDFs for background ingestion and inspect persisted document status.")
    render_upload_section(client)
    st.divider()
    render_document_library_section(client)
