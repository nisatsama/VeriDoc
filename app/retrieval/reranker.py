"""Optional cross-encoder reranker interface (disabled by default)."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any, Protocol, runtime_checkable

from app.retrieval.models import RetrievedChunk


@runtime_checkable
class RerankerProtocol(Protocol):
    """Interface for optional post-fusion candidate rerankers."""

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Rescore and return up to top_k candidates."""


class NoOpReranker:
    """Default pass-through reranker that preserves RRF ordering."""

    def rerank(
        self,
        query: str,  # noqa: ARG002
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Return candidates truncated to top_k without modifying scores or order."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        return list(candidates[:top_k])


def _default_cross_encoder_loader(model_name: str, device: str | None) -> Any:
    """Lazy-load sentence-transformers CrossEncoder only when reranking is enabled."""
    from sentence_transformers import CrossEncoder

    kwargs: dict[str, Any] = {}
    if device:
        kwargs["device"] = device
    return CrossEncoder(model_name, **kwargs)


class CrossEncoderReranker:
    """Optional cross-encoder reranker (requires explicit enablement)."""

    def __init__(
        self,
        *,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        device: str | None = None,
        model: Any = None,
        model_loader: Callable[[str, str | None], Any] | None = None,
    ) -> None:
        self._model_name = model_name
        self._device = device
        self._model = model
        self._model_loader = model_loader or _default_cross_encoder_loader

    def _get_model(self) -> Any:
        if self._model is None:
            self._model = self._model_loader(self._model_name, self._device)
        return self._model

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Score (query, candidate.content) pairs and sort descending by score."""
        if top_k <= 0:
            raise ValueError("top_k must be positive")
        if not candidates:
            return []

        model = self._get_model()
        pairs = [(query, candidate.content) for candidate in candidates]
        scores = model.predict(pairs)

        rescored = [
            replace(candidate, rerank_score=float(score))
            for candidate, score in zip(candidates, scores, strict=True)
        ]
        rescored.sort(
            key=lambda item: (
                -(item.rerank_score if item.rerank_score is not None else float("-inf")),
                -item.rrf_score,
                str(item.document_id),
                item.chunk_index,
            )
        )
        return rescored[:top_k]
