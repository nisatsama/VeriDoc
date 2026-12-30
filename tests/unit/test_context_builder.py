"""Unit tests for token-budgeted context assembly, deduplication, ordering, and history."""

import uuid

import pytest
from app.llm.context import (
    estimate_tokens,
    select_and_order_context_chunks,
    trim_history_to_budget,
)
from app.retrieval.models import RetrievedChunk


def _chunk(
    content: str,
    *,
    doc_id: uuid.UUID | None = None,
    filename: str = "doc.pdf",
    page_number: int = 1,
    chunk_index: int = 0,
    rrf_score: float = 0.03,
    rerank_score: float | None = None,
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=doc_id or uuid.uuid4(),
        filename=filename,
        content=content,
        page_number=page_number,
        chunk_index=chunk_index,
        token_count=None,
        rrf_score=rrf_score,
        rerank_score=rerank_score,
    )


@pytest.mark.unit
def test_select_and_order_deduplicates_and_enforces_token_budget() -> None:
    shared_doc = uuid.uuid4()
    c_best = _chunk("Alpha fact " * 30, doc_id=shared_doc, chunk_index=0, rrf_score=0.05)
    c_dup = _chunk("Alpha fact " * 30, doc_id=shared_doc, chunk_index=0, rrf_score=0.04)
    c_mid = _chunk("Beta fact " * 30, chunk_index=1, rrf_score=0.03)
    c_low = _chunk("Gamma fact " * 30, chunk_index=2, rrf_score=0.01)

    single_cost = estimate_tokens(c_best.content) + 32
    result = select_and_order_context_chunks(
        [c_low, c_dup, c_best, c_mid],
        token_budget=single_cost * 2 + 10,
        order_mode="relevance_edges",
    )
    assert len(result.selected_chunks) == 2
    assert len(result.dropped_chunks) == 2
    assert result.truncated is True
    assert result.used_tokens <= result.budget_tokens
    assert result.selected_chunks[0].chunk_id == c_best.chunk_id

    # Always retains highest-scoring chunk even when its size exceeds budget.
    tiny = select_and_order_context_chunks([c_best, c_mid], token_budget=10)
    assert [c.chunk_id for c in tiny.selected_chunks] == [c_best.chunk_id]


@pytest.mark.unit
def test_context_ordering_modes_relevance_edges_and_document_order() -> None:
    c1 = _chunk("one", filename="b.pdf", page_number=2, chunk_index=0, rerank_score=0.9)
    c2 = _chunk("two", filename="a.pdf", page_number=1, chunk_index=1, rerank_score=0.7)
    c3 = _chunk("three", filename="a.pdf", page_number=1, chunk_index=0, rerank_score=0.5)
    c4 = _chunk("four", filename="b.pdf", page_number=1, chunk_index=0, rerank_score=0.3)

    edges = select_and_order_context_chunks(
        [c4, c2, c3, c1], token_budget=1000, order_mode="relevance_edges"
    )
    assert [c.chunk_id for c in edges.selected_chunks] == [
        c1.chunk_id,
        c3.chunk_id,
        c4.chunk_id,
        c2.chunk_id,
    ]

    doc_ordered = select_and_order_context_chunks(
        [c4, c2, c3, c1], token_budget=1000, order_mode="document_order"
    )
    assert [c.chunk_id for c in doc_ordered.selected_chunks] == [
        c3.chunk_id,
        c2.chunk_id,
        c4.chunk_id,
        c1.chunk_id,
    ]


@pytest.mark.unit
def test_trim_history_to_budget_keeps_most_recent_turns() -> None:
    history = [
        ("Old question 1", "Old answer 1 " * 20),
        ("Recent question 2", "Short answer 2"),
        ("Latest question 3", "Short answer 3"),
    ]
    trimmed = trim_history_to_budget(history, max_turns=2, token_budget=200)
    assert trimmed == (
        ("Recent question 2", "Short answer 2"),
        ("Latest question 3", "Short answer 3"),
    )

    tight = trim_history_to_budget(history, max_turns=3, token_budget=25)
    assert len(tight) == 1
    assert tight[0][0] == "Latest question 3"
    assert trim_history_to_budget(history, max_turns=0, token_budget=200) == ()
