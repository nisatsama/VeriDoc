"""Embedding generation interface, local Sentence Transformers, and Gemini API embedders."""

import math
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from pydantic import SecretStr

from app.core.config import Settings
from app.core.constants import EmbeddingProviderName
from app.core.exceptions import EmbeddingError


@runtime_checkable
class EmbeddingEncoderProtocol(Protocol):
    """Minimal structural protocol matching SentenceTransformer.encode."""

    def encode(
        self,
        sentences: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
        convert_to_numpy: bool = True,
        show_progress_bar: bool = False,
    ) -> Any:
        """Encode input sentences into dense vectors."""


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Abstract interface for text embedding providers."""

    @property
    def model_name(self) -> str:
        """Return configured embedding model identifier."""

    @property
    def dimension(self) -> int:
        """Return expected embedding vector dimensionality."""

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Generate embedding vectors for a sequence of document passages."""

    def embed_query(self, query: str) -> list[float]:
        """Generate an embedding vector for a search query."""


def l2_normalize(vector: Sequence[float]) -> list[float]:
    """Return L2-normalized copy of vector, raising EmbeddingError on invalid values."""
    values = [float(x) for x in vector]
    if not values:
        raise EmbeddingError("Cannot normalize an empty embedding vector.")
    if any(not math.isfinite(x) for x in values):
        raise EmbeddingError("Embedding vector contains non-finite values.")

    norm = math.sqrt(sum(x * x for x in values))
    if norm <= 0.0:
        raise EmbeddingError("Embedding vector has zero norm and cannot be L2-normalized.")
    return [x / norm for x in values]


def _default_model_loader(model_name: str, device: str | None) -> EmbeddingEncoderProtocol:
    """Lazy-load SentenceTransformer so unit tests and API startup avoid eager weight load."""
    from sentence_transformers import SentenceTransformer

    kwargs: dict[str, Any] = {}
    if device:
        kwargs["device"] = device
    return SentenceTransformer(model_name, **kwargs)


class SentenceTransformerEmbedder:
    """Generate fixed-dimension L2-normalized embeddings via Sentence Transformers."""

    def __init__(
        self,
        *,
        model_name: str = "BAAI/bge-small-en-v1.5",
        dimension: int = 384,
        batch_size: int = 32,
        normalize: bool = True,
        query_instruction: str = "Represent this sentence for searching relevant passages: ",
        device: str | None = None,
        model: EmbeddingEncoderProtocol | None = None,
        model_loader: Callable[[str, str | None], EmbeddingEncoderProtocol] | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size
        self._normalize = normalize
        self._query_instruction = query_instruction
        self._device = device
        self._model: EmbeddingEncoderProtocol | None = model
        self._model_loader = model_loader or _default_model_loader

    @classmethod
    def from_settings(cls, settings: Settings) -> "SentenceTransformerEmbedder":
        """Build an embedder configured from application Settings."""
        return cls(
            model_name=settings.embedding_model_name,
            dimension=settings.embedding_dimension,
            batch_size=settings.embedding_batch_size,
            normalize=settings.embedding_normalize,
            query_instruction=settings.embedding_query_instruction,
            device=settings.embedding_device,
        )

    @property
    def model_name(self) -> str:
        """Return configured Sentence Transformer model name."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Return configured vector dimension (384 for BAAI/bge-small-en-v1.5)."""
        return self._dimension

    def _get_model(self) -> EmbeddingEncoderProtocol:
        """Load and cache the underlying encoder on first use."""
        if self._model is None:
            try:
                self._model = self._model_loader(self._model_name, self._device)
            except Exception as exc:
                raise EmbeddingError(
                    f"Failed to load embedding model '{self._model_name}'.",
                    details={"error_type": type(exc).__name__},
                ) from exc
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document passages into validated vectors of length self.dimension."""
        if not texts:
            return []

        prepared: list[str] = []
        for idx, text in enumerate(texts):
            stripped = text.strip()
            if not stripped:
                raise ValueError(f"Document text at index {idx} must not be empty.")
            prepared.append(stripped)

        return self._encode_batch(prepared)

    def embed_query(self, query: str) -> list[float]:
        """Embed a query string (with optional BGE retrieval instruction prefix)."""
        stripped = query.strip()
        if not stripped:
            raise ValueError("Query text must not be empty.")

        prompted = f"{self._query_instruction}{stripped}" if self._query_instruction else stripped
        vectors = self._encode_batch([prompted])
        return vectors[0]

    def _encode_batch(self, inputs: list[str]) -> list[list[float]]:
        """Invoke encoder and enforce shape, finiteness, and optional L2 normalization."""
        model = self._get_model()
        try:
            raw = model.encode(
                inputs,
                batch_size=self._batch_size,
                normalize_embeddings=self._normalize,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                "Embedding inference failed.",
                details={"error_type": type(exc).__name__},
            ) from exc

        import numpy as np

        array = np.asarray(raw, dtype=np.float64)
        if array.ndim == 1 and len(inputs) == 1:
            array = array.reshape(1, -1)

        if array.ndim != 2 or array.shape[0] != len(inputs):
            raise EmbeddingError(
                f"Expected embedding batch shape ({len(inputs)}, {self._dimension}), "
                f"got {tuple(array.shape)}."
            )

        if array.shape[1] != self._dimension:
            raise EmbeddingError(
                f"Expected embedding dimension {self._dimension}, got {array.shape[1]}."
            )

        results: list[list[float]] = []
        for row in array.tolist():
            if self._normalize:
                results.append(l2_normalize(row))
            else:
                if any(not math.isfinite(float(x)) for x in row):
                    raise EmbeddingError("Embedding vector contains non-finite values.")
                results.append([float(x) for x in row])

        return results


class CachedQueryEmbedder:
    """Bounded LRU+TTL cache wrapping embed_query() on any EmbeddingProvider."""

    def __init__(
        self,
        delegate: EmbeddingProvider,
        *,
        max_entries: int = 256,
        ttl_seconds: float = 3600.0,
    ) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._delegate = delegate
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._cache: dict[str, tuple[float, list[float]]] = {}
        self.cache_hits: int = 0
        self.cache_misses: int = 0

    @property
    def model_name(self) -> str:
        """Delegate embedding model identifier."""
        return self._delegate.model_name

    @property
    def dimension(self) -> int:
        """Delegate embedding vector dimensionality."""
        return self._delegate.dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Pass batch document embeddings straight through (uncached)."""
        return self._delegate.embed_documents(texts)

    def embed_query(self, query: str) -> list[float]:
        """Return cached query vector when fresh, else compute and store."""
        import time

        normalized = " ".join(query.strip().split())
        if not normalized:
            raise ValueError("Query text must not be empty.")
        key = f"{self.model_name}:{self.dimension}:{normalized}"

        now = time.monotonic()
        entry = self._cache.get(key)
        if entry is not None:
            expires_at, vector = entry
            if now < expires_at:
                self.cache_hits += 1
                # Refresh insertion order for LRU eviction.
                self._cache.pop(key)
                self._cache[key] = entry
                return list(vector)
            self._cache.pop(key, None)

        self.cache_misses += 1
        computed = self._delegate.embed_query(normalized)
        self._cache[key] = (now + self._ttl_seconds, list(computed))
        while len(self._cache) > self._max_entries:
            oldest_key = next(iter(self._cache))
            self._cache.pop(oldest_key, None)
        return computed

    def clear(self) -> None:
        """Clear cached query vectors and reset counters."""
        self._cache.clear()
        self.cache_hits = 0
        self.cache_misses = 0


class GeminiEmbedder:
    """Generate fixed-dimension (default 384) embeddings via Google Gemini Embedding API."""

    def __init__(
        self,
        *,
        api_key: SecretStr | None,
        model_name: str = "gemini-embedding-001",
        dimension: int = 384,
        batch_size: int = 32,
        normalize: bool = True,
        max_retries: int = 2,
        retry_backoff_seconds: float = 1.0,
        client: Any | None = None,
    ) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive")
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if client is None and (api_key is None or not api_key.get_secret_value().strip()):
            raise EmbeddingError(
                "GEMINI_API_KEY is required when EMBEDDING_PROVIDER=gemini.",
            )
        self._api_key = api_key
        self._model_name = model_name
        self._dimension = dimension
        self._batch_size = batch_size
        self._normalize = normalize
        self._max_retries = max(0, int(max_retries))
        self._retry_backoff_seconds = max(0.0, float(retry_backoff_seconds))
        self._client = client

    @staticmethod
    def _is_retryable_error(exc: Exception) -> bool:
        code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
        if code in {429, 500, 502, 503, 504}:
            return True
        msg = str(exc).upper()
        return any(tok in msg for tok in ("RESOURCE_EXHAUSTED", "429", "UNAVAILABLE", "TIMEOUT"))

    @classmethod
    def from_settings(cls, settings: Settings) -> "GeminiEmbedder":
        """Build a GeminiEmbedder configured from application Settings."""
        return cls(
            api_key=settings.gemini_api_key,
            model_name=settings.gemini_embedding_model,
            dimension=settings.embedding_dimension,
            batch_size=settings.embedding_batch_size,
            normalize=settings.embedding_normalize,
        )

    @property
    def model_name(self) -> str:
        """Return configured Gemini embedding model name."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Return configured vector dimensionality (384 matches pgvector schema)."""
        return self._dimension

    def _get_client(self) -> Any:
        if self._client is None:
            from google import genai

            assert self._api_key is not None
            self._client = genai.Client(api_key=self._api_key.get_secret_value())
        return self._client

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed document passages using RETRIEVAL_DOCUMENT task type in bounded batches."""
        if not texts:
            return []
        prepared: list[str] = []
        for idx, text in enumerate(texts):
            stripped = text.strip()
            if not stripped:
                raise ValueError(f"Document text at index {idx} must not be empty.")
            prepared.append(stripped)

        results: list[list[float]] = []
        for start in range(0, len(prepared), self._batch_size):
            batch = prepared[start : start + self._batch_size]
            results.extend(self._embed_batch(batch, task_type="RETRIEVAL_DOCUMENT"))
        return results

    def embed_query(self, query: str) -> list[float]:
        """Embed a search query using RETRIEVAL_QUERY task type."""
        stripped = query.strip()
        if not stripped:
            raise ValueError("Query text must not be empty.")
        return self._embed_batch([stripped], task_type="RETRIEVAL_QUERY")[0]

    def _embed_batch(self, inputs: list[str], *, task_type: str) -> list[list[float]]:
        import time

        from google.genai import types

        client = self._get_client()
        response: Any = None
        last_exc: Exception | None = None
        for attempt in range(self._max_retries + 1):
            try:
                response = client.models.embed_content(
                    model=self._model_name,
                    contents=inputs,
                    config=types.EmbedContentConfig(
                        task_type=task_type,
                        output_dimensionality=self._dimension,
                    ),
                )
                last_exc = None
                break
            except EmbeddingError:
                raise
            except Exception as exc:
                last_exc = exc
                if attempt < self._max_retries and self._is_retryable_error(exc):
                    if self._retry_backoff_seconds > 0:
                        time.sleep(self._retry_backoff_seconds * (2**attempt))
                    continue
                break

        if last_exc is not None:
            raise EmbeddingError(
                "Gemini embedding request failed.",
                details={"error_type": type(last_exc).__name__, "model": self._model_name},
            ) from last_exc

        raw_embeddings = getattr(response, "embeddings", None)
        if not raw_embeddings or len(raw_embeddings) != len(inputs):
            actual = len(raw_embeddings) if raw_embeddings is not None else 0
            raise EmbeddingError(
                f"Expected {len(inputs)} embeddings from Gemini, got {actual}.",
            )

        vectors: list[list[float]] = []
        for item in raw_embeddings:
            values = getattr(item, "values", None)
            if values is None or len(values) != self._dimension:
                got_dim = len(values) if values is not None else 0
                raise EmbeddingError(
                    f"Expected embedding dimension {self._dimension}, got {got_dim}."
                )
            floats = [float(x) for x in values]
            if self._normalize:
                vectors.append(l2_normalize(floats))
            else:
                if any(not math.isfinite(x) for x in floats):
                    raise EmbeddingError("Embedding vector contains non-finite values.")
                vectors.append(floats)
        return vectors


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    """Construct the configured EmbeddingProvider (local BGE default or Gemini API)."""
    if settings.embedding_provider == EmbeddingProviderName.GEMINI:
        return GeminiEmbedder.from_settings(settings)
    return SentenceTransformerEmbedder.from_settings(settings)
