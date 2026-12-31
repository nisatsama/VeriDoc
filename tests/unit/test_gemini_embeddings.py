"""Unit tests for GeminiEmbedder (384-dim) and build_embedding_provider factory."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any

import pytest
from app.core.config import Settings
from app.core.constants import EmbeddingProviderName
from app.core.exceptions import EmbeddingError
from app.ingestion.embeddings import (
    GeminiEmbedder,
    SentenceTransformerEmbedder,
    build_embedding_provider,
)
from pydantic import SecretStr


class _FakeGeminiModels:
    def __init__(self, *, dim: int = 384, fail: bool = False) -> None:
        self.dim = dim
        self.fail = fail
        self.calls: list[dict[str, Any]] = []

    def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
        self.calls.append({"model": model, "contents": list(contents), "config": config})
        if self.fail:
            raise RuntimeError("boom AIzaSecretDoNotLeak12345")
        embeddings = [
            SimpleNamespace(values=[float(idx + 1)] + [0.0] * (self.dim - 1))
            for idx in range(len(contents))
        ]
        return SimpleNamespace(embeddings=embeddings)


class _FakeGeminiClient:
    def __init__(self, *, dim: int = 384, fail: bool = False) -> None:
        self.models = _FakeGeminiModels(dim=dim, fail=fail)


@pytest.mark.unit
def test_gemini_embedder_batches_normalizes_and_sets_task_type() -> None:
    """GeminiEmbedder requests 384-dim vectors with correct task types and L2 normalization."""
    fake_client = _FakeGeminiClient(dim=384)
    embedder = GeminiEmbedder(
        api_key=SecretStr("fake-key"),
        model_name="gemini-embedding-001",
        dimension=384,
        batch_size=2,
        normalize=True,
        client=fake_client,
    )

    doc_vecs = embedder.embed_documents(["doc one", "doc two", "doc three"])
    assert len(doc_vecs) == 3
    assert all(len(v) == 384 for v in doc_vecs)
    assert math.isclose(math.sqrt(sum(x * x for x in doc_vecs[0])), 1.0, rel_tol=1e-6)
    assert len(fake_client.models.calls) == 2
    assert fake_client.models.calls[0]["config"].task_type == "RETRIEVAL_DOCUMENT"
    assert fake_client.models.calls[0]["config"].output_dimensionality == 384

    q_vec = embedder.embed_query("search query")
    assert len(q_vec) == 384
    assert fake_client.models.calls[-1]["config"].task_type == "RETRIEVAL_QUERY"


@pytest.mark.unit
def test_gemini_embedder_validates_key_dimensions_and_redacts_errors() -> None:
    """GeminiEmbedder fails clearly on missing key, wrong dim, and hides provider secrets."""
    with pytest.raises(EmbeddingError, match="GEMINI_API_KEY"):
        GeminiEmbedder(api_key=None)

    wrong_dim = GeminiEmbedder(
        api_key=SecretStr("fake-key"),
        dimension=384,
        client=_FakeGeminiClient(dim=128),
    )
    with pytest.raises(EmbeddingError, match="dimension 384"):
        wrong_dim.embed_query("hello")

    failing = GeminiEmbedder(
        api_key=SecretStr("AIzaSecretDoNotLeak12345"),
        dimension=384,
        client=_FakeGeminiClient(fail=True),
    )
    with pytest.raises(EmbeddingError) as exc_info:
        failing.embed_query("hello")
    assert "AIzaSecretDoNotLeak12345" not in exc_info.value.message


@pytest.mark.unit
def test_build_embedding_provider_selects_local_or_gemini(test_settings: Settings) -> None:
    """Factory preserves local BGE by default and returns GeminiEmbedder when configured."""
    local_provider = build_embedding_provider(
        test_settings.model_copy(update={"embedding_provider": EmbeddingProviderName.LOCAL})
    )
    assert isinstance(local_provider, SentenceTransformerEmbedder)

    gemini_settings = test_settings.model_copy(
        update={
            "embedding_provider": EmbeddingProviderName.GEMINI,
            "gemini_api_key": SecretStr("fake-gemini-key"),
            "gemini_embedding_model": "gemini-embedding-001",
            "embedding_dimension": 384,
        }
    )
    gemini_provider = build_embedding_provider(gemini_settings)
    assert isinstance(gemini_provider, GeminiEmbedder)
    assert gemini_settings.active_embedding_model_name == "gemini-embedding-001"


@pytest.mark.unit
def test_gemini_embedder_retries_transient_429_quota_errors() -> None:
    """GeminiEmbedder retries 429/RESOURCE_EXHAUSTED errors cleanly up to max_retries."""
    attempts = 0

    class _FlakyModels:
        def embed_content(self, *, model: str, contents: list[str], config: Any) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[1.0] + [0.0] * 383) for _ in contents]
            )

    class _FlakyClient:
        def __init__(self) -> None:
            self.models = _FlakyModels()

    embedder = GeminiEmbedder(
        api_key=SecretStr("fake-key"),
        dimension=384,
        max_retries=2,
        retry_backoff_seconds=0.0,
        client=_FlakyClient(),
    )
    vec = embedder.embed_query("retry test")
    assert len(vec) == 384
    assert attempts == 2
