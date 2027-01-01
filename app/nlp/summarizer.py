"""Extractive summarization interface and TF-IDF TextRank implementation."""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol, runtime_checkable

from app.nlp.models import DocumentSummary
from app.nlp.segmentation import split_sentences

if TYPE_CHECKING:
    import numpy as np


@runtime_checkable
class SummarizerProtocol(Protocol):
    """Interface implemented by extractive or abstractive summarizers."""

    @property
    def method_name(self) -> str:
        """Stable identifier describing the summarizer."""

    def summarize(self, text: str, *, max_sentences: int = 3) -> DocumentSummary:
        """Return a grounded summary preserving source facts."""


def _pagerank_scores(
    similarity: np.ndarray, *, damping: float = 0.85, iters: int = 30
) -> np.ndarray:
    """Run deterministic power-iteration PageRank over a sentence similarity graph."""
    import numpy as np

    n = similarity.shape[0]
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.array([1.0], dtype=np.float64)

    graph = similarity.copy()
    np.fill_diagonal(graph, 0.0)
    row_sums = graph.sum(axis=1, keepdims=True)
    transition = np.divide(
        graph,
        row_sums,
        out=np.full_like(graph, 1.0 / n, dtype=np.float64),
        where=row_sums > 0.0,
    )

    scores = np.full(n, 1.0 / n, dtype=np.float64)
    base = (1.0 - damping) / n
    for _ in range(iters):
        scores = base + damping * transition.T.dot(scores)
    return scores


class TextRankSummarizer:
    """Grounded extractive summarizer using TF-IDF cosine graph + PageRank."""

    method_name: str = "tfidf-textrank-v1"

    def summarize(self, text: str, *, max_sentences: int = 3) -> DocumentSummary:
        """Select up to max_sentences verbatim salient sentences in reading order."""
        if max_sentences <= 0:
            return DocumentSummary(text="", sentences=[], method=self.method_name)

        sentences = [s for s in split_sentences(text) if len(s) >= 20]
        if not sentences:
            fallback = split_sentences(text)[:max_sentences]
            return DocumentSummary(
                text=" ".join(fallback)[:4000],
                sentences=fallback,
                method=self.method_name,
            )

        if len(sentences) <= max_sentences:
            return DocumentSummary(
                text=" ".join(sentences)[:4000],
                sentences=sentences,
                method=self.method_name,
            )

        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        vectorizer = TfidfVectorizer(
            stop_words="english",
            lowercase=True,
            sublinear_tf=True,
            max_features=3000,
        )
        try:
            matrix = vectorizer.fit_transform(sentences)
        except ValueError:
            selected = sentences[:max_sentences]
            return DocumentSummary(
                text=" ".join(selected)[:4000],
                sentences=selected,
                method=self.method_name,
            )

        similarity = cosine_similarity(matrix)
        scores = _pagerank_scores(similarity)
        ranked_indices = [int(i) for i in np.argsort(-scores)]

        # MMR-style redundancy dampening avoids picking near-duplicate sentences.
        chosen: list[int] = []
        for idx in ranked_indices:
            if any(similarity[idx, prev] > 0.75 for prev in chosen):
                continue
            chosen.append(idx)
            if len(chosen) >= max_sentences:
                break

        # Restore reading order for coherent summary flow.
        chosen.sort()
        selected_sentences = [sentences[i] for i in chosen]
        summary_text = " ".join(selected_sentences)[:4000]
        return DocumentSummary(
            text=summary_text,
            sentences=selected_sentences,
            method=self.method_name,
        )
