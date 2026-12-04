"""UI components for rendering verified citations, evidence chunks, and abstentions."""

from __future__ import annotations

import streamlit as st

from frontend.formatting import has_complete_citation_metadata
from frontend.models import AnswerStatus, ChatQueryResponseModel, VerifiedCitationModel

ABSTENTION_REASON_LABELS: dict[str, str] = {
    "NO_RETRIEVED_EVIDENCE": "No matching evidence passages were retrieved.",
    "LLM_INSUFFICIENT_EVIDENCE": "Retrieved passages did not contain sufficient facts to answer.",
    "ALL_CITATIONS_FAILED_VERIFICATION": (
        "Generated citations failed deterministic provenance checks."
    ),
    "NO_VALID_CITATIONS": "No verified citations remained to support the response.",
    "WEAK_OR_UNRELATED_EVIDENCE": "Retrieved passages lacked sufficient topical relevance.",
    "UNRESOLVED_CONTRADICTION": "Retrieved sources contain conflicting or ambiguous claims.",
    "ANSWER_BEYOND_EVIDENCE": "Draft answer contained claims not verified in retrieved chunks.",
}


def format_abstention_reason(reason: str | None) -> str:
    """Return a user-friendly explanation alongside any backend abstention code."""
    if not reason:
        return "Insufficient supporting evidence in the selected document scope."
    friendly = ABSTENTION_REASON_LABELS.get(reason)
    if friendly:
        return f"{friendly} (`{reason}`)"
    return f"Insufficient supporting evidence (`{reason}`)"


def render_citation_card(citation: VerifiedCitationModel, index: int) -> None:
    """Render a single backend-verified citation card with explicit provenance status."""
    complete = has_complete_citation_metadata(citation)
    with st.container(border=True):
        header_col, status_col = st.columns([3, 1])
        with header_col:
            filename_display = citation.filename.strip() or "Missing filename"
            st.markdown(f"**[{index}] {filename_display}** — Page {citation.page_number}")
        with status_col:
            if complete:
                st.success("Verified")
            else:
                st.warning("Incomplete Metadata")

        quote_display = citation.quoted_text.strip()
        if quote_display:
            st.markdown(f"> {quote_display}")
        else:
            st.warning("Supporting quote text is missing.")

        st.caption(f"Document ID: `{citation.document_id}` · Chunk ID: `{citation.chunk_id}`")


def render_chat_response(response: ChatQueryResponseModel) -> None:
    """Render one complete Q&A turn with explicit citation vs. abstention separation."""
    with st.chat_message("user"):
        st.markdown(response.question)

    with st.chat_message("assistant"):
        is_abstained = response.abstained or response.status == AnswerStatus.INSUFFICIENT_EVIDENCE

        if is_abstained:
            st.warning(
                f"**Abstained — Evidence Insufficient**\n\n"
                f"{format_abstention_reason(response.abstention_reason)}"
            )
            if response.answer and response.answer.strip():
                st.markdown(response.answer)
            if response.sufficiency_explanation:
                st.caption(f"Explanation: {response.sufficiency_explanation}")
        else:
            st.markdown("### Answer")
            st.markdown(response.answer)
            if response.sufficiency_explanation:
                st.caption(f"Sufficiency check: {response.sufficiency_explanation}")

            st.markdown("#### Verified Citations")
            if response.citations:
                for idx, citation in enumerate(response.citations, start=1):
                    render_citation_card(citation, idx)
            else:
                st.info("No verified citations were returned by the backend.")

        if response.metadata.invalid_citation_count > 0:
            st.info(
                f"Backend citation verification stripped "
                f"{response.metadata.invalid_citation_count} unverified citation reference(s)."
            )

        with st.expander(
            f"Supporting Retrieved Evidence ({len(response.evidence)} chunk(s)) & Telemetry",
            expanded=False,
        ):
            if not response.evidence:
                st.caption("No supporting chunks were retrieved.")
            else:
                st.caption(
                    "Retrieved chunks below show raw search candidates returned by hybrid "
                    "retrieval (`lexical` + `vector` + RRF)."
                )
                for rank, chunk in enumerate(response.evidence, start=1):
                    st.markdown(
                        f"**Candidate {rank}: `{chunk.filename}` (Page {chunk.page_number}, "
                        f"Chunk {chunk.chunk_index}, RRF `{chunk.rrf_score:.4f}`)**"
                    )
                    st.text(chunk.content)
                    st.caption(f"Document ID: `{chunk.document_id}` · Chunk ID: `{chunk.chunk_id}`")

            st.divider()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Provider / Model", f"{response.metadata.provider}")
            m2.metric("Latency", f"{response.metadata.latency_ms} ms")
            m3.metric(
                "Retrieval Hits (Lex / Vec)",
                f"{response.metadata.lexical_hit_count} / {response.metadata.vector_hit_count}",
            )
            m4.metric("Total Tokens", response.metadata.token_usage.total_tokens)
            st.caption(
                f"Query ID: `{response.query_id}` · Request ID: `{response.metadata.request_id}` · "
                f"Model: `{response.metadata.model}` · Reranked: `{response.metadata.reranked}`"
            )
