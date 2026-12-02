"""Unit tests for embedding generation interface, normalization, and validation."""

import math
from typing import Any

import numpy as np
import pytest
from app.core.config import Settings
from app.core.exceptions import EmbeddingError
from app.ingestion.embeddings import SentenceTransformerEmbedder, l2_normalize


class _FakeEncoder:
    """Deterministic fake SentenceTransformer encoder for offline unit tests."""

    def __init__(self, *, dimension: int = 384, scale: float = 3.0) -> None:
        self.dimension = dimension
        self.scale = scale
        self.calls: list[list[str]] = []

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,  # noqa: ARG002
        normalize_embeddings: bool = True,  # noqa: ARG002
        convert_to_numpy: bool = True,  # noqa: ARG002
        show_progress_bar: bool = False,  # noqa: ARG002
    ) -> Any:
        self.calls.append(list(sentences))
        rows = []
        for idx, _ in enumerate(sentences):
            vec = np.zeros(self.dimension, dtype=np.float32)
            vec[idx % self.dimension] = self.scale
            vec[(idx + 1) % self.dimension] = self.scale
            rows.append(vec)
        return np.vstack(rows)


@pytest.mark.unit
def test_l2_normalize_returns_unit_vector_and_rejects_invalid_inputs() -> None:
    """l2_normalize produces unit-norm vectors and rejects empty/zero/non-finite inputs."""
    normalized = l2_normalize([3.0, 4.0])
    assert math.isclose(normalized[0], 0.6, rel_tol=1e-9)
    assert math.isclose(normalized[1], 0.8, rel_tol=1e-9)
    assert math.isclose(math.sqrt(sum(x * x for x in normalized)), 1.0, rel_tol=1e-9)

    with pytest.raises(EmbeddingError):
        l2_normalize([])
    with pytest.raises(EmbeddingError):
        l2_normalize([0.0, 0.0, 0.0])
    with pytest.raises(EmbeddingError):
        l2_normalize([1.0, float("nan")])


@pytest.mark.unit
def test_embedder_from_settings_uses_bge_small_defaults() -> None:
    """Settings wire BAAI/bge-small-en-v1.5 and 384 dimensions cleanly."""
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    embedder = SentenceTransformerEmbedder.from_settings(settings)

    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert embedder.dimension == 384


@pytest.mark.unit
def test_embed_documents_produces_384d_l2_normalized_vectors() -> None:
    """embed_documents returns 384-dim unit-norm vectors and handles empty input."""
    fake = _FakeEncoder(dimension=384, scale=5.0)
    embedder = SentenceTransformerEmbedder(model=fake)

    assert embedder.embed_documents([]) == []

    vectors = embedder.embed_documents(["  First passage.  ", "Second passage."])
    assert len(vectors) == 2
    assert fake.calls == [["First passage.", "Second passage."]]
    for vec in vectors:
        assert len(vec) == 384
        norm = math.sqrt(sum(x * x for x in vec))
        assert math.isclose(norm, 1.0, rel_tol=1e-6)


@pytest.mark.unit
def test_embed_query_applies_instruction_prefix_and_normalizes() -> None:
    """embed_query prepends BGE retrieval instruction when configured."""
    fake = _FakeEncoder(dimension=384, scale=2.0)
    embedder = SentenceTransformerEmbedder(
        model=fake,
        query_instruction="Represent this sentence for searching relevant passages: ",
    )

    vector = embedder.embed_query("  What is the leave policy? ")
    assert len(vector) == 384
    assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1.0, rel_tol=1e-6)
    assert fake.calls == [
        ["Represent this sentence for searching relevant passages: What is the leave policy?"]
    ]


@pytest.mark.unit
def test_embedder_rejects_blank_texts_and_lazy_loads_once() -> None:
    """Blank texts fail with ValueError and model_loader executes lazily once."""
    load_calls: list[tuple[str, str | None]] = []
    fake = _FakeEncoder(dimension=384)

    def _loader(name: str, device: str | None) -> _FakeEncoder:
        load_calls.append((name, device))
        return fake

    embedder = SentenceTransformerEmbedder(device="cpu", model_loader=_loader)
    assert load_calls == []

    with pytest.raises(ValueError):
        embedder.embed_documents(["   "])
    with pytest.raises(ValueError):
        embedder.embed_query("   ")
    assert load_calls == []

    embedder.embed_documents(["Valid chunk"])
    embedder.embed_query("Valid query")
    assert load_calls == [("BAAI/bge-small-en-v1.5", "cpu")]


@pytest.mark.unit
def test_embedder_raises_embedding_error_on_wrong_dimension_or_failure() -> None:
    """Dimension mismatches and loader/inference exceptions raise EmbeddingError."""
    wrong_dim = SentenceTransformerEmbedder(dimension=384, model=_FakeEncoder(dimension=768))
    with pytest.raises(EmbeddingError):
        wrong_dim.embed_documents(["hello"])

    def _broken_loader(_name: str, _device: str | None) -> _FakeEncoder:
        raise RuntimeError("weights missing")

    broken = SentenceTransformerEmbedder(model_loader=_broken_loader)
    with pytest.raises(EmbeddingError):
        broken.embed_query("hello")
