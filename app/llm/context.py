"""Token-budgeted context selection, deduplication, and ordering for grounded RAG prompts."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal
from uuid import UUID

from app.retrieval.models import RetrievedChunk

OrderMode = Literal["relevance_edges", "document_order"]


def estimate_tokens(text: str) -> int:
    """Estimate token count deterministically (~4 chars/token, min 1 for non-empty text)."""
    stripped = text.strip()
    if not stripped:
        return 0
    return max(1, (len(stripped) + 3) // 4)


def _chunk_priority_score(chunk: RetrievedChunk) -> float:
    if chunk.rerank_score is not None:
        return chunk.rerank_score
    return chunk.rrf_score


@dataclass(frozen=True, slots=True)
class ContextSelectionResult:
    """Outcome of selecting and ordering evidence chunks within a token budget."""

    selected_chunks: tuple[RetrievedChunk, ...]
    dropped_chunks: tuple[RetrievedChunk, ...]
    used_tokens: int
    budget_tokens: int
    truncated: bool


def select_and_order_context_chunks(
    chunks: Sequence[RetrievedChunk],
    *,
    token_budget: int = 3000,
    order_mode: OrderMode = "relevance_edges",
    overhead_per_chunk_tokens: int = 32,
) -> ContextSelectionResult:
    """Deduplicate, budget-trim, and order retrieved chunks for prompt construction.

    - Deduplicates by `(document_id, chunk_index)` and normalized content.
    - Guarantees the highest-scoring chunk is kept if chunks exist (even if tight budget).
    - `relevance_edges` places top chunks at the start and end to mitigate lost-in-the-middle.
    - `document_order` groups selected chunks by `(filename, page_number, chunk_index)`.
    """
    if token_budget <= 0:
        raise ValueError("token_budget must be positive")
    if not chunks:
        return ContextSelectionResult(
            selected_chunks=(),
            dropped_chunks=(),
            used_tokens=0,
            budget_tokens=token_budget,
            truncated=False,
        )

    ranked = sorted(
        chunks,
        key=lambda c: (-_chunk_priority_score(c), str(c.document_id), c.chunk_index),
    )

    seen_keys: set[tuple[UUID, int]] = set()
    seen_texts: set[str] = set()
    deduped: list[RetrievedChunk] = []
    dropped: list[RetrievedChunk] = []

    for chunk in ranked:
        key = (chunk.document_id, chunk.chunk_index)
        norm_text = " ".join(chunk.content.lower().split())
        if key in seen_keys or norm_text in seen_texts:
            dropped.append(chunk)
            continue
        seen_keys.add(key)
        seen_texts.add(norm_text)
        deduped.append(chunk)

    selected: list[RetrievedChunk] = []
    used_tokens = 0
    for chunk in deduped:
        cost = estimate_tokens(chunk.content) + overhead_per_chunk_tokens
        if not selected or (used_tokens + cost <= token_budget):
            selected.append(chunk)
            used_tokens += cost
        else:
            dropped.append(chunk)

    if order_mode == "document_order":
        ordered = sorted(selected, key=lambda c: (c.filename, c.page_number, c.chunk_index))
    elif len(selected) >= 3:
        # Place highest-priority items at the edges (index 0, 2, ... then reversed odd indices).
        front = selected[0::2]
        back = list(reversed(selected[1::2]))
        ordered = front + back
    else:
        ordered = selected

    return ContextSelectionResult(
        selected_chunks=tuple(ordered),
        dropped_chunks=tuple(dropped),
        used_tokens=used_tokens,
        budget_tokens=token_budget,
        truncated=bool(dropped),
    )


def trim_history_to_budget(
    history: Sequence[tuple[str, str]],
    *,
    max_turns: int = 4,
    token_budget: int = 600,
) -> tuple[tuple[str, str], ...]:
    """Keep the most recent (question, answer) turns fitting within count and token limits."""
    if max_turns <= 0 or token_budget <= 0 or not history:
        return ()

    recent = list(history[-max_turns:])
    kept: list[tuple[str, str]] = []
    used = 0
    for question, answer in reversed(recent):
        cost = estimate_tokens(question) + estimate_tokens(answer) + 12
        if kept and used + cost > token_budget:
            break
        if not kept and cost > token_budget:
            break
        kept.append((question, answer))
        used += cost

    kept.reverse()
    return tuple(kept)
