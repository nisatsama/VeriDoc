"""Ask Documents page: scoped grounded question answering and session history."""

from __future__ import annotations

from uuid import UUID

import streamlit as st

from frontend.api_client import VeriDocAPIClient
from frontend.exceptions import BackendAPIError, BackendConnectionError
from frontend.models import (
    AnswerStatus,
    ChatQueryRequestModel,
    ChatQueryResponseModel,
    DocumentModel,
)
from frontend.pages import render_backend_error


def build_chat_request(
    *,
    question: str,
    scope_mode: str,
    selected_document_ids: list[str],
    top_k: int,
    use_reranker: bool,
) -> ChatQueryRequestModel:
    """Build a validated ChatQueryRequestModel from UI controls."""
    doc_uuids: list[UUID] | None = None
    if scope_mode == "Selected document(s)":
        doc_uuids = [UUID(doc_id) for doc_id in selected_document_ids]

    return ChatQueryRequestModel(
        question=question.strip(),
        document_ids=doc_uuids,
        top_k=top_k,
        use_reranker=use_reranker,
    )


def _render_basic_response(entry: ChatQueryResponseModel) -> None:
    """Render structured response text cleanly inside conversation history."""
    with st.chat_message("user"):
        st.markdown(entry.question)

    with st.chat_message("assistant"):
        if entry.abstained or entry.status == AnswerStatus.INSUFFICIENT_EVIDENCE:
            reason = entry.abstention_reason or entry.sufficiency_explanation
            st.warning(f"Abstained (Insufficient Evidence): {reason}")
        else:
            st.markdown(entry.answer)
            st.caption(
                f"Verified citations: {len(entry.citations)} · "
                f"Latency: {entry.metadata.latency_ms} ms"
            )


def _format_ready_doc(doc: DocumentModel) -> str:
    pages = f"{doc.page_count}p" if doc.page_count is not None else "?p"
    return f"{doc.filename} ({pages}, {str(doc.id)[:8]})"


def render_chat_page(client: VeriDocAPIClient) -> None:
    """Render document-scoped grounded question answering."""
    st.title("Ask Documents")
    st.caption(
        "Submit natural-language questions against completed documents. "
        "VeriDoc verifies citations against persisted chunks and abstains when "
        "evidence is insufficient."
    )

    try:
        all_docs = client.list_all_documents()
    except (BackendConnectionError, BackendAPIError) as exc:
        render_backend_error(exc, context="Could not load documents for Q&A")
        return

    ready_docs = [doc for doc in all_docs.items if doc.status.value == "COMPLETED"]
    if not ready_docs:
        if all_docs.items:
            st.info(
                "Uploaded documents exist, but none have reached `COMPLETED` status yet. "
                "Open **Document Library** to track ingestion progress."
            )
        else:
            st.info(
                "No documents are available yet. Upload and process a PDF in "
                "**Document Library** before asking questions."
            )
        return

    ready_by_id = {str(doc.id): doc for doc in ready_docs}
    ready_ids = list(ready_by_id.keys())

    preselected = st.session_state.get("selected_document_id")
    default_selection = [preselected] if preselected in ready_by_id else [ready_ids[0]]

    with st.container(border=True):
        scope_mode = st.radio(
            "Search Scope",
            options=["Selected document(s)", "All completed documents"],
            horizontal=True,
            key="chat_scope_mode",
        )

        selected_doc_ids: list[str] = []
        if scope_mode == "Selected document(s)":
            selected_doc_ids = st.multiselect(
                "Select completed document(s)",
                options=ready_ids,
                default=default_selection,
                format_func=lambda doc_id: _format_ready_doc(ready_by_id[doc_id]),
                key="chat_selected_doc_ids",
            )
        else:
            st.caption(f"Querying across all {len(ready_docs)} completed document(s).")

        with st.expander("Retrieval Settings", expanded=False):
            c1, c2 = st.columns(2)
            with c1:
                top_k = st.slider(
                    "Evidence chunks to retrieve (`top_k`)",
                    min_value=1,
                    max_value=20,
                    value=client.settings.default_top_k,
                    key="chat_top_k",
                )
            with c2:
                use_reranker = st.checkbox(
                    "Enable cross-encoder reranker (if configured on backend)",
                    value=False,
                    key="chat_use_reranker",
                )

    history: list[ChatQueryResponseModel] = st.session_state.setdefault("chat_history", [])
    hist_col, clear_col = st.columns([4, 1])
    with hist_col:
        st.caption(
            f"Session conversation history: {len(history)} turn(s) "
            "(stored in browser session state)."
        )
    with clear_col:
        if history and st.button("Clear History", key="clear_chat_history_btn"):
            st.session_state["chat_history"] = []
            st.rerun()

    for entry in history:
        _render_basic_response(entry)

    with st.form("ask_documents_form", clear_on_submit=True):
        question_input = st.text_area(
            "Ask a question about the selected document(s)",
            placeholder="Example: How many days of paid time off do salaried employees accrue?",
            max_chars=2000,
            key="chat_question_input",
        )
        submitted = st.form_submit_button("Ask Question", type="primary")

    if submitted:
        cleaned_question = question_input.strip()
        if not cleaned_question:
            st.error("Please enter a non-empty question.")
            return
        if scope_mode == "Selected document(s)" and not selected_doc_ids:
            st.error("Please select at least one completed document or switch scope to All.")
            return

        request = build_chat_request(
            question=cleaned_question,
            scope_mode=scope_mode,
            selected_document_ids=selected_doc_ids,
            top_k=top_k,
            use_reranker=use_reranker,
        )
        with st.spinner("Searching documents and verifying citations..."):
            try:
                answer_payload = client.query_documents(request)
            except (BackendConnectionError, BackendAPIError) as exc:
                render_backend_error(exc, context="Query failed")
            else:
                history.append(answer_payload)
                st.rerun()
