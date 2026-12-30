"""Redis-backed fixed-window API rate limiter with safe fail-open/fail-closed behavior."""

from __future__ import annotations

import asyncio
import hashlib
import logging
import time
from dataclasses import dataclass
from typing import Any, Protocol, runtime_checkable

from redis.exceptions import RedisError

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RateLimitResult:
    """Decision returned by a rate limiter check."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int


@runtime_checkable
class RateLimiterProtocol(Protocol):
    """Minimal async rate-limiter interface."""

    async def check(
        self,
        *,
        bucket: str,
        subject: str,
        limit: int,
        window_seconds: int = 60,
    ) -> RateLimitResult:
        """Increment and check whether the request is within the allowed quota."""


def _build_window_key(
    bucket: str, subject: str, window_seconds: int, now_ts: float
) -> tuple[str, int]:
    digest = hashlib.sha256(subject.encode("utf-8")).hexdigest()[:24]
    window_id = int(now_ts // window_seconds)
    retry_after = max(1, window_seconds - int(now_ts % window_seconds))
    return f"veridoc:rl:{bucket}:{digest}:{window_id}", retry_after


class RedisRateLimiter:
    """Atomic Redis INCR + EXPIRE fixed-window rate limiter."""

    def __init__(
        self,
        redis_client: Any,
        *,
        fail_open: bool = True,
        timeout_seconds: float = 1.5,
    ) -> None:
        self._redis = redis_client
        self._fail_open = fail_open
        self._timeout_seconds = timeout_seconds

    async def check(
        self,
        *,
        bucket: str,
        subject: str,
        limit: int,
        window_seconds: int = 60,
    ) -> RateLimitResult:
        """Check request quota using Redis INCR; fail open or closed on Redis error."""
        now_ts = time.time()
        key, retry_after = _build_window_key(bucket, subject, window_seconds, now_ts)
        try:
            async with asyncio.timeout(self._timeout_seconds):
                count = int(await self._redis.incr(key))
                if count == 1:
                    await self._redis.expire(key, window_seconds)
        except (RedisError, OSError, TimeoutError, ValueError) as exc:
            logger.warning(
                "Redis rate limiter check failed",
                extra={
                    "bucket": bucket,
                    "fail_open": self._fail_open,
                    "error_type": type(exc).__name__,
                },
            )
            if self._fail_open:
                return RateLimitResult(
                    allowed=True,
                    limit=limit,
                    remaining=limit,
                    retry_after_seconds=retry_after,
                )
            return RateLimitResult(
                allowed=False,
                limit=limit,
                remaining=0,
                retry_after_seconds=retry_after,
            )

        remaining = max(0, limit - count)
        return RateLimitResult(
            allowed=count <= limit,
            limit=limit,
            remaining=remaining,
            retry_after_seconds=retry_after,
        )


class InMemoryRateLimiter:
    """Process-local fixed-window rate limiter for deterministic unit tests."""

    def __init__(self) -> None:
        self._counts: dict[str, int] = {}

    async def check(
        self,
        *,
        bucket: str,
        subject: str,
        limit: int,
        window_seconds: int = 60,
    ) -> RateLimitResult:
        now_ts = time.time()
        key, retry_after = _build_window_key(bucket, subject, window_seconds, now_ts)
        count = self._counts.get(key, 0) + 1
        self._counts[key] = count
        return RateLimitResult(
            allowed=count <= limit,
            limit=limit,
            remaining=max(0, limit - count),
            retry_after_seconds=retry_after,
        )
