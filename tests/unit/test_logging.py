"""Unit tests for structured logging configuration and formatters."""

import json
import logging
import sys

import pytest
from app.core.constants import LogFormat
from app.core.logging import (
    ConsoleLogFormatter,
    JsonLogFormatter,
    configure_logging,
    redact_sensitive_text,
    request_id_var,
)


@pytest.mark.unit
def test_json_log_formatter_serializes_record_and_context() -> None:
    """JsonLogFormatter produces valid JSON with standard fields and extras."""
    formatter = JsonLogFormatter()
    record = logging.LogRecord(
        name="veridoc.test",
        level=logging.INFO,
        pathname=__file__,
        lineno=10,
        msg="Document check %s",
        args=("ok",),
        exc_info=None,
    )
    record.document_id = "doc-123"

    rendered = formatter.format(record)
    parsed = json.loads(rendered)

    assert parsed["level"] == "INFO"
    assert parsed["logger"] == "veridoc.test"
    assert parsed["message"] == "Document check ok"
    assert parsed["context"]["document_id"] == "doc-123"
    assert "timestamp" in parsed


@pytest.mark.unit
def test_configure_logging_sets_root_level_and_format() -> None:
    """configure_logging applies requested level and formatter to root logger."""
    configure_logging(log_level="WARNING", log_format=LogFormat.CONSOLE)
    root = logging.getLogger()

    assert root.level == logging.WARNING
    assert len(root.handlers) == 1
    assert not isinstance(root.handlers[0].formatter, JsonLogFormatter)

    configure_logging(log_level="INFO", log_format=LogFormat.JSON)
    assert root.level == logging.INFO
    assert isinstance(root.handlers[0].formatter, JsonLogFormatter)


@pytest.mark.unit
def test_log_formatters_redact_secrets_and_preserve_token_counts() -> None:
    """Formatters scrub API keys, DSN passwords, bearer tokens, and secret extras."""
    fake_key = "AIzaFakeSecretKeyForFormatterTest123"
    fake_db_pw = "SuperSecretDbPass999"
    token_secret = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"

    msg = (
        f"Failed with key={fake_key}, "
        f"dsn=postgresql+asyncpg://veridoc:{fake_db_pw}@postgres:5432/veridoc, "
        f"Authorization: Bearer {token_secret}"
    )
    scrubbed = redact_sensitive_text(msg)
    assert fake_key not in scrubbed
    assert fake_db_pw not in scrubbed
    assert token_secret not in scrubbed

    try:
        raise RuntimeError(f"Crash leaking {fake_key} and password={fake_db_pw}")
    except RuntimeError:
        exc_info = sys.exc_info()

    record = logging.LogRecord(
        name="veridoc.test",
        level=logging.ERROR,
        pathname=__file__,
        lineno=42,
        msg=msg,
        args=(),
        exc_info=exc_info,
    )
    record.api_key = fake_key
    record.prompt_tokens = 150
    record.nested = {"db_password": fake_db_pw, "total_tokens": 200}

    ctx_token = request_id_var.set("req-redact-01")
    try:
        json_out = JsonLogFormatter().format(record)
        console_out = ConsoleLogFormatter().format(record)
    finally:
        request_id_var.reset(ctx_token)

    for rendered in (json_out, console_out):
        assert fake_key not in rendered
        assert fake_db_pw not in rendered
        assert token_secret not in rendered

    parsed = json.loads(json_out)
    assert parsed["context"]["request_id"] == "req-redact-01"
    assert parsed["context"]["api_key"] == "[REDACTED]"
    assert parsed["context"]["prompt_tokens"] == 150
    assert parsed["context"]["nested"]["db_password"] == "[REDACTED]"
    assert parsed["context"]["nested"]["total_tokens"] == 200
    assert "[REDACTED_API_KEY]" in parsed["exception"]
