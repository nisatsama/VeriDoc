"""Structured logging configuration for VeriDoc."""

import json
import logging
import re
import sys
from contextvars import ContextVar
from datetime import UTC, datetime
from typing import Any

from app.core.constants import LogFormat

request_id_var: ContextVar[str | None] = ContextVar("veridoc_request_id", default=None)

_REDACTION_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Google / Gemini API keys (e.g. AIza...)
    (re.compile(r"AIza[0-9A-Za-z_-]{10,}"), "[REDACTED_API_KEY]"),
    # Bearer tokens
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[REDACTED_TOKEN]"),
    # Database or Redis connection URL credentials
    (
        re.compile(
            r"(?i)((?:postgres(?:ql(?:\+[a-z0-9_]+)?)?|rediss?):\/\/[^:@/\s]+:)([^@/\s]+)(@)"
        ),
        r"\1[REDACTED]\3",
    ),
    # Explicit key=value / key: value secret assignments
    (
        re.compile(
            r"(?i)\b((?:gemini_)?api[_-]?key|password|passwd|secret|"
            r"access[_-]?token|authorization)(\s*[:=]\s*)(['\"]?)([^\s'\",;}]{4,})\3"
        ),
        r"\1\2\3[REDACTED]\3",
    ),
)

_SENSITIVE_KEY_SUBSTRINGS: tuple[str, ...] = (
    "api_key",
    "apikey",
    "access_key",
    "password",
    "passwd",
    "secret",
    "token",
    "authorization",
)


def redact_sensitive_text(text: str) -> str:
    """Redact common API keys, bearer tokens, DSN passwords, and secret assignments."""
    redacted = text
    for pattern, replacement in _REDACTION_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _is_sensitive_key(key: str) -> bool:
    lowered = key.lower()
    if lowered in {"prompt_tokens", "completion_tokens", "total_tokens", "token_count"}:
        return False
    return any(part in lowered for part in _SENSITIVE_KEY_SUBSTRINGS)


def _redact_value(value: Any, *, key: str | None = None) -> Any:
    """Recursively sanitize strings and mappings before writing structured logs."""
    if key is not None and _is_sensitive_key(key):
        return "[REDACTED]"
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, dict):
        return {k: _redact_value(v, key=str(k)) for k, v in value.items()}
    if isinstance(value, list):
        return [_redact_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_redact_value(item) for item in value)
    return value


_RESERVED_RECORD_ATTRS = {
    "args",
    "asctime",
    "created",
    "exc_info",
    "exc_text",
    "filename",
    "funcName",
    "levelname",
    "levelno",
    "lineno",
    "module",
    "msecs",
    "message",
    "msg",
    "name",
    "pathname",
    "process",
    "processName",
    "relativeCreated",
    "stack_info",
    "thread",
    "threadName",
    "taskName",
}


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        """Serialize a LogRecord and custom extras into JSON."""
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": redact_sensitive_text(record.getMessage()),
        }

        extra_fields = {
            key: _redact_value(value, key=key)
            for key, value in record.__dict__.items()
            if key not in _RESERVED_RECORD_ATTRS and not key.startswith("_")
        }
        if extra_fields:
            payload["context"] = extra_fields

        current_request_id = request_id_var.get()
        if current_request_id and "request_id" not in extra_fields:
            payload.setdefault("context", {})["request_id"] = current_request_id

        if record.exc_info:
            payload["exception"] = redact_sensitive_text(self.formatException(record.exc_info))

        return json.dumps(payload, default=str, ensure_ascii=False)


class ConsoleLogFormatter(logging.Formatter):
    """Format log records cleanly for local human-readable console output."""

    def __init__(self) -> None:
        super().__init__(
            fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )

    def format(self, record: logging.LogRecord) -> str:
        """Render console log lines with sensitive-data redaction."""
        return redact_sensitive_text(super().format(record))


def configure_logging(
    log_level: str = "INFO",
    log_format: LogFormat | str = LogFormat.JSON,
) -> None:
    """Configure root and framework loggers with consistent formatting."""
    resolved_format = LogFormat(log_format)
    formatter: logging.Formatter = (
        JsonLogFormatter() if resolved_format == LogFormat.JSON else ConsoleLogFormatter()
    )

    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(formatter)

    root_logger = logging.getLogger()
    root_logger.handlers.clear()
    root_logger.addHandler(handler)
    root_logger.setLevel(log_level.upper())

    for logger_name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        framework_logger = logging.getLogger(logger_name)
        framework_logger.handlers.clear()
        framework_logger.propagate = True
        framework_logger.setLevel(log_level.upper())
