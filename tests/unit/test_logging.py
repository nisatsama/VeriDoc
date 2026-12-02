"""Unit tests for structured logging configuration and formatters."""

import json
import logging

import pytest
from app.core.constants import LogFormat
from app.core.logging import JsonLogFormatter, configure_logging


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
