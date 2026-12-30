"""Fail-open Redis caching helpers with tenant-safe keys and O(1) version invalidation."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Any, Protocol, runtime_checkable

from redis.exceptions import RedisError

logger = logging.getLogger(__name__)

_DEFAULT_NAMESPACE = "global"


@runtime_checkable
class CacheBackendProtocol(Protocol):
    """Minimal async cache interface implemented by Redis and in-memory test backends."""

    async def get_json(self, key: str) -> Any | None:
        """Return decoded JSON value or None on miss/error."""

    async def set_json(self, key: str, value: Any, *, ttl_seconds: int) -> None:
        """Persist JSON-serializable value with bounded TTL."""

    async def get_version(self, namespace: str = _DEFAULT_NAMESPACE) -> int:
        """Return current monotonic corpus version for cache-key isolation."""

    async def bump_version(self, namespace: str = _DEFAULT_NAMESPACE) -> int:
        """Atomically increment namespace corpus version to invalidate stale caches in O(1)."""


def _version_key(namespace: str) -> str:
    safe_ns = namespace.strip() or _DEFAULT_NAMESPACE
    return f"veridoc:corpus_version:{safe_ns}"


def build_cache_key(prefix: str, payload: dict[str, Any], *, namespace: str = "global") -> str:
    """Build deterministic SHA-256 cache key scoped to prefix and caller namespace."""
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    safe_ns = namespace.strip() or _DEFAULT_NAMESPACE
    return f"veridoc:{prefix}:{safe_ns}:{digest}"


class RedisCacheBackend:
    """Async Redis JSON cache that fails open cleanly on transient Redis errors."""

    def __init__(self, redis_client: Any, *, timeout_seconds: float = 1.5) -> None:
        self._redis = redis_client
        self._timeout_seconds = timeout_seconds

    async def get_json(self, key: str) -> Any | None:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                raw = await self._redis.get(key)
            if raw is None:
                return None
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8")
            return json.loads(raw)
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning("Redis cache GET failed", extra={"error_type": type(exc).__name__})
            return None

    async def set_json(self, key: str, value: Any, *, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        try:
            serialized = json.dumps(value, ensure_ascii=False)
            async with asyncio.timeout(self._timeout_seconds):
                await self._redis.set(key, serialized, ex=ttl_seconds)
        except (RedisError, OSError, TimeoutError, TypeError, ValueError) as exc:
            logger.warning("Redis cache SET failed", extra={"error_type": type(exc).__name__})

    async def get_version(self, namespace: str = _DEFAULT_NAMESPACE) -> int:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                raw = await self._redis.get(_version_key(namespace))
            if raw is None:
                return 0
            return int(raw)
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning(
                "Redis corpus version GET failed",
                extra={"error_type": type(exc).__name__},
            )
            return 0

    async def bump_version(self, namespace: str = _DEFAULT_NAMESPACE) -> int:
        try:
            async with asyncio.timeout(self._timeout_seconds):
                return int(await self._redis.incr(_version_key(namespace)))
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning(
                "Redis corpus version INCR failed",
                extra={"error_type": type(exc).__name__},
            )
            return 0


class InMemoryTTLCache:
    """Bounded LRU+TTL cache strictly for unit tests and local micro-benchmarks."""

    def __init__(self, *, max_entries: int = 512) -> None:
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self._max_entries = max_entries
        self._entries: OrderedDict[str, tuple[float, str]] = OrderedDict()
        self._versions: dict[str, int] = {}

    async def get_json(self, key: str) -> Any | None:
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, serialized = entry
        if time.monotonic() >= expires_at:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return json.loads(serialized)

    async def set_json(self, key: str, value: Any, *, ttl_seconds: int) -> None:
        if ttl_seconds <= 0:
            return
        serialized = json.dumps(value, ensure_ascii=False)
        expires_at = time.monotonic() + ttl_seconds
        self._entries[key] = (expires_at, serialized)
        self._entries.move_to_end(key)
        while len(self._entries) > self._max_entries:
            self._entries.popitem(last=False)

    async def get_version(self, namespace: str = _DEFAULT_NAMESPACE) -> int:
        safe_ns = namespace.strip() or _DEFAULT_NAMESPACE
        return self._versions.get(safe_ns, 0)

    async def bump_version(self, namespace: str = _DEFAULT_NAMESPACE) -> int:
        safe_ns = namespace.strip() or _DEFAULT_NAMESPACE
        next_val = self._versions.get(safe_ns, 0) + 1
        self._versions[safe_ns] = next_val
        return next_val
