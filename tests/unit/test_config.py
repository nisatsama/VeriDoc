"""Unit tests for application settings and validation."""

import pytest
from app.core.config import Settings
from app.core.constants import Environment, LogFormat
from pydantic import ValidationError


@pytest.mark.unit
def test_settings_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    """Default settings load cleanly when no overrides are provided."""
    for var in ("APP_NAME", "APP_ENV", "LOG_LEVEL", "LOG_FORMAT", "DATABASE_URL"):
        monkeypatch.delenv(var, raising=False)

    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.app_name == "VeriDoc"
    assert settings.app_env == Environment.DEVELOPMENT
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.log_level == "INFO"
    assert settings.log_format == LogFormat.JSON


@pytest.mark.unit
def test_settings_normalizes_prefix_and_log_level() -> None:
    """API prefix trailing slash and lowercase log level are normalized."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        api_v1_prefix="/api/v1/",
        log_level="debug",
    )
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.log_level == "DEBUG"


@pytest.mark.unit
def test_settings_rejects_invalid_database_scheme() -> None:
    """Non-PostgreSQL database URLs fail Pydantic validation."""
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,  # type: ignore[call-arg]
            database_url="sqlite:///./local.db",  # type: ignore[arg-type]
        )


@pytest.mark.unit
def test_settings_rejects_invalid_log_level() -> None:
    """Unsupported log levels fail validation."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="TRACE")  # type: ignore[call-arg]
