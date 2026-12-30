"""HTTP middleware for safe request correlation IDs."""

import logging
import re
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import Response

from app.core.logging import request_id_var
from app.core.metrics import metrics

logger = logging.getLogger(__name__)

REQUEST_ID_HEADER = "X-Request-ID"
_REQUEST_ID_SAFE_RE = re.compile(r"^[A-Za-z0-9._:-]{1,64}$")


def resolve_request_id(header_value: str | None) -> str:
    """Use caller-provided safe correlation ID or generate a fresh UUID hex ID."""
    if header_value is not None:
        cleaned = header_value.strip()
        if cleaned and _REQUEST_ID_SAFE_RE.match(cleaned):
            return cleaned
    return uuid.uuid4().hex


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Assign a sanitized X-Request-ID to every request, log context, and response."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Bind correlation ID to request.state and ContextVar for the request lifetime."""
        request_id = resolve_request_id(request.headers.get(REQUEST_ID_HEADER))
        request.state.request_id = request_id
        token = request_id_var.set(request_id)
        try:
            response = await call_next(request)
        finally:
            request_id_var.reset(token)

        response.headers[REQUEST_ID_HEADER] = request_id
        return response


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach baseline HTTP security headers to every response."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Apply conservative security headers and disable caching on API routes."""
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Permissions-Policy",
            "geolocation=(), microphone=(), camera=()",
        )
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")
        return response


def _route_label(request: Request) -> str:
    """Use matched FastAPI route template to avoid unbounded UUID label cardinality."""
    route = request.scope.get("route")
    route_path = getattr(route, "path", None)
    if isinstance(route_path, str) and route_path:
        return route_path
    return "unmatched"


class RequestMetricsMiddleware(BaseHTTPMiddleware):
    """Record HTTP request counts, latencies, and concise structured access logs."""

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        """Measure request duration and emit low-cardinality metrics + access log."""
        started = time.perf_counter()
        status_code = 500
        try:
            response = await call_next(request)
            status_code = response.status_code
            return response
        finally:
            duration_s = max(0.0, time.perf_counter() - started)
            route_path = _route_label(request)
            status_class = f"{status_code // 100}xx"
            metrics.inc(
                "veridoc_http_requests_total",
                labels={
                    "method": request.method,
                    "route": route_path,
                    "status_class": status_class,
                },
                help_text="Total HTTP requests processed by VeriDoc API.",
            )
            metrics.observe(
                "veridoc_http_request_duration_seconds",
                duration_s,
                labels={"method": request.method, "route": route_path},
                help_text="HTTP request duration in seconds.",
            )
            if route_path != "/metrics":
                logger.info(
                    "HTTP request completed",
                    extra={
                        "request_id": getattr(request.state, "request_id", None),
                        "method": request.method,
                        "route": route_path,
                        "status_code": status_code,
                        "duration_ms": round(duration_s * 1000.0, 2),
                    },
                )
