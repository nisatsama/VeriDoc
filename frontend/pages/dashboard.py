"""Dashboard page: live backend connectivity, library counts, and recent documents."""

from __future__ import annotations

import streamlit as st

from frontend.api_client import VeriDocAPIClient
from frontend.exceptions import BackendAPIError, BackendConnectionError
from frontend.formatting import (
    format_file_size,
    format_timestamp,
    get_status_label_and_tone,
    summarize_document_counts,
)
from frontend.models import DocumentStatus
from frontend.pages import render_backend_error


def render_dashboard_page(client: VeriDocAPIClient) -> None:
    """Render system connectivity, verified document metrics, and recent documents."""
    st.title("VeriDoc Dashboard")
    st.caption(
        "Overview of API readiness and uploaded PDF library status retrieved directly "
        "from the FastAPI backend."
    )

    col_refresh, _ = st.columns([1, 5])
    with col_refresh:
        if st.button("Refresh Overview", key="dashboard_refresh_btn", use_container_width=True):
            st.rerun()

    st.subheader("System & API Connectivity")
    api_reachable = False
    try:
        health = client.check_health()
        api_reachable = True
        col_api, col_db, col_redis = st.columns(3)
        with col_api:
            st.metric("API Status", health.status.upper())
        with col_db:
            st.metric("PostgreSQL / pgvector", health.checks.database.upper())
        with col_redis:
            st.metric("Redis Queue", health.checks.redis.upper())

        if health.status != "ok":
            st.warning(
                "Backend API responded in a degraded state. Check PostgreSQL and Redis readiness."
            )
    except (BackendConnectionError, BackendAPIError) as exc:
        render_backend_error(exc, context="Unable to reach backend health check")

    if not api_reachable:
        st.info(
            "Verify that the FastAPI server is running and BACKEND_BASE_URL points to it "
            f"(currently `{client.settings.backend_base_url}`)."
        )
        return

    st.divider()
    st.subheader("Document Library Overview")
    try:
        doc_list = client.list_all_documents()
    except (BackendConnectionError, BackendAPIError) as exc:
        render_backend_error(exc, context="Failed to load document overview")
        return

    counts = summarize_document_counts(doc_list.items)
    in_flight = counts[DocumentStatus.QUEUED.value] + counts[DocumentStatus.PROCESSING.value]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Documents", doc_list.total)
    m2.metric("Completed (Ready)", counts[DocumentStatus.COMPLETED.value])
    m3.metric("Queued / Processing", in_flight)
    m4.metric("Failed", counts[DocumentStatus.FAILED.value])

    if doc_list.total > len(doc_list.items):
        st.caption(
            f"Showing status breakdown across the newest {len(doc_list.items)} of "
            f"{doc_list.total} documents."
        )

    st.subheader("Recent Documents")
    if not doc_list.items:
        st.info(
            "No PDF documents have been uploaded yet. Open **Document Library** from the "
            "sidebar to upload your first document."
        )
        return

    recent_rows = []
    for doc in doc_list.items[:10]:
        label, _ = get_status_label_and_tone(doc.status.value)
        recent_rows.append(
            {
                "Filename": doc.filename,
                "Status": label,
                "Pages": doc.page_count if doc.page_count is not None else "—",
                "Size": format_file_size(doc.file_size),
                "Uploaded": format_timestamp(doc.created_at),
                "Document ID": str(doc.id),
            }
        )
    st.dataframe(recent_rows, use_container_width=True, hide_index=True)
