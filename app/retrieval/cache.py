"""Tenant-safe, version-invalidated cache adapter for hybrid retrieval results."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any
from uuid import UUID

from app.core.cache import CacheBackendProtocol, build_cache_key
from app.retrieval.models import RetrievalFilters, RetrievalMode, RetrievedChunk


def serialize_chunks(chunks: Sequence[RetrievedChunk]) -> list[dict[str, Any]]:
    """Serialize RetrievedChunk objects into JSON-safe dictionaries."""
    return [
        {
            "chunk_id": str(c.chunk_id),
            "document_id": str(c.document_id),
            "filename": c.filename,
            "content": c.content,
            "page_number": c.page_number,
            "chunk_index": c.chunk_index,
            "token_count": c.token_count,
            "rrf_score": c.rrf_score,
            "lexical_score": c.lexical_score,
            "lexical_rank": c.lexical_rank,
            "vector_score": c.vector_score,
            "vector_rank": c.vector_rank,
            "rerank_score": c.rerank_score,
            "matched_identifiers": list(c.matched_identifiers),
            "section_title": c.section_title,
            "section_level": c.section_level,
        }
        for c in chunks
    ]


def deserialize_chunks(items: Sequence[dict[str, Any]]) -> list[RetrievedChunk]:
    """Reconstruct RetrievedChunk objects from cached JSON payloads."""
    return [
        RetrievedChunk(
            chunk_id=UUID(item["chunk_id"]),
            document_id=UUID(item["document_id"]),
            filename=item["filename"],
            content=item["content"],
            page_number=int(item["page_number"]),
            chunk_index=int(item["chunk_index"]),
            token_count=item.get("token_count"),
            rrf_score=float(item["rrf_score"]),
            lexical_score=item.get("lexical_score"),
            lexical_rank=item.get("lexical_rank"),
            vector_score=item.get("vector_score"),
            vector_rank=item.get("vector_rank"),
            rerank_score=item.get("rerank_score"),
            matched_identifiers=tuple(item.get("matched_identifiers") or ()),
            section_title=item.get("section_title"),
            section_level=item.get("section_level"),
        )
        for item in items
    ]


class RetrievalCache:
    """Versioned retrieval result cache preventing stale or cross-namespace reads."""

    def __init__(
        self,
        backend: CacheBackendProtocol,
        *,
        ttl_seconds: int = 300,
    ) -> None:
        self._backend = backend
        self._ttl_seconds = ttl_seconds

    async def build_key(
        self,
        *,
        query: str,
        document_ids: Sequence[UUID] | None,
        mode: RetrievalMode,
        top_k: int,
        candidate_k: int,
        rrf_k: int,
        want_rerank: bool,
        filters: RetrievalFilters | None,
        namespace: str = "global",
    ) -> str:
        """Compute version-pinned key incorporating every retrieval parameter."""
        version = await self._backend.get_version(namespace)
        payload = {
            "v": version,
            "q": " ".join(query.strip().lower().split()),
            "docs": sorted(str(d) for d in (document_ids or ())),
            "mode": mode.value,
            "top_k": top_k,
            "candidate_k": candidate_k,
            "rrf_k": rrf_k,
            "rerank": want_rerank,
            "filters": (
                {
                    "categories": list(filters.categories),
                    "source_formats": list(filters.source_formats),
                    "languages": list(filters.languages),
                    "section_query": (filters.section_query or "").lower(),
                }
                if filters is not None and not filters.is_empty
                else None
            ),
        }
        return build_cache_key("retrieval", payload, namespace=namespace)

    async def get(self, key: str) -> dict[str, Any] | None:
        """Fetch cached retrieval payload or None."""
        raw = await self._backend.get_json(key)
        if not isinstance(raw, dict) or "chunks" not in raw:
            return None
        return raw

    async def set(
        self,
        key: str,
        *,
        chunks: Sequence[RetrievedChunk],
        lexical_hit_count: int,
        vector_hit_count: int,
        reranked: bool,
        candidate_count: int,
    ) -> None:
        """Store retrieval payload with configured TTL."""
        await self._backend.set_json(
            key,
            {
                "chunks": serialize_chunks(chunks),
                "lexical_hit_count": lexical_hit_count,
                "vector_hit_count": vector_hit_count,
                "reranked": reranked,
                "candidate_count": candidate_count,
            },
            ttl_seconds=self._ttl_seconds,
        )

    async def invalidate_namespace(self, namespace: str = "global") -> int:
        """Invalidate all cached retrieval entries for namespace in O(1)."""
        return await self._backend.bump_version(namespace)
