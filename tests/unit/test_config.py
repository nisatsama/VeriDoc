"""Unit tests for application settings and validation."""

from pathlib import Path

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


@pytest.mark.unit
def test_docker_compose_aligns_embedding_env_vars_between_api_and_worker() -> None:
    """api and worker services must pass identical embedding configuration variables."""
    compose_path = Path(__file__).resolve().parents[2] / "docker-compose.yml"
    lines = compose_path.read_text(encoding="utf-8").splitlines()

    def _service_env_keys(service_name: str) -> set[str]:
        in_service = False
        in_env = False
        keys: set[str] = set()
        for line in lines:
            if line.startswith("  ") and not line.startswith("   ") and line.strip().endswith(":"):
                in_service = line.strip() == f"{service_name}:"
                in_env = False
                continue
            if not in_service:
                continue
            if line.strip() == "environment:":
                in_env = True
                continue
            if in_env:
                if line.startswith("      ") and ":" in line:
                    key = line.strip().split(":", 1)[0]
                    if key.startswith("EMBEDDING_") and "CACHE" not in key:
                        keys.add(key)
                elif line.strip() and not line.startswith("      "):
                    in_env = False
        return keys

    api_keys = _service_env_keys("api")
    worker_keys = _service_env_keys("worker")
    expected = {
        "EMBEDDING_MODEL_NAME",
        "EMBEDDING_DIMENSION",
        "EMBEDDING_BATCH_SIZE",
        "EMBEDDING_NORMALIZE",
        "EMBEDDING_QUERY_INSTRUCTION",
        "EMBEDDING_DEVICE",
    }
    assert api_keys == expected
    assert worker_keys == expected
