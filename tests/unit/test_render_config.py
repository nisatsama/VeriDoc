"""Unit tests for Render deployment readiness (URL normalization, Blueprint, startup script)."""

from __future__ import annotations

from pathlib import Path

import pytest
from app.core.config import Settings
from pydantic import ValidationError

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw_url", "expected"),
    [
        (
            "postgres://veridoc:secret@dpg-abc.oregon-postgres.render.com/veridoc",
            "postgresql+asyncpg://veridoc:secret@dpg-abc.oregon-postgres.render.com/veridoc",
        ),
        (
            "postgresql://veridoc:secret@dpg-abc.oregon-postgres.render.com/veridoc",
            "postgresql+asyncpg://veridoc:secret@dpg-abc.oregon-postgres.render.com/veridoc",
        ),
        (
            "postgresql+asyncpg://veridoc:secret@localhost:5434/veridoc",
            "postgresql+asyncpg://veridoc:secret@localhost:5434/veridoc",
        ),
        (
            "postgresql+psycopg://veridoc:secret@localhost:5434/veridoc",
            "postgresql+psycopg://veridoc:secret@localhost:5434/veridoc",
        ),
    ],
)
def test_settings_normalizes_render_postgres_urls(raw_url: str, expected: str) -> None:
    """Render postgres:// and postgresql:// URLs normalize to postgresql+asyncpg://."""
    settings = Settings(_env_file=None, database_url=raw_url)  # type: ignore[call-arg,arg-type]
    assert settings.database_url.get_secret_value() == expected


@pytest.mark.unit
def test_settings_still_rejects_non_postgres_urls() -> None:
    """Non-PostgreSQL schemes remain rejected after Render URL normalization."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_url="mysql://user:pass@host/db")  # type: ignore[call-arg,arg-type]


@pytest.mark.unit
def test_render_blueprint_and_start_script_integrity() -> None:
    """Verify render.yaml uses strictly free plans, no paid disks, sync: false secrets, and LF."""
    render_yaml = (_REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
    assert 'postgresMajorVersion: "16"' in render_yaml
    assert "type: keyvalue" in render_yaml
    assert "healthCheckPath: /health/ready" in render_yaml
    assert "healthCheckPath: /_stcore/health" in render_yaml
    assert "plan: free" in render_yaml
    assert "plan: starter" not in render_yaml
    assert "plan: standard" not in render_yaml
    assert "plan: basic-" not in render_yaml
    assert "\n    disk:" not in render_yaml
    assert "mountPath:" not in render_yaml
    assert "STORAGE_DIR" in render_yaml
    assert "/tmp/veridoc_storage" in render_yaml
    assert "GEMINI_API_KEY" in render_yaml
    assert "AUTH_API_KEYS" in render_yaml
    assert "VERIDOC_API_KEY" in render_yaml
    assert "sync: false" in render_yaml
    assert "AIza" not in render_yaml
    assert "veridoc_dev_password" not in render_yaml

    script_bytes = (_REPO_ROOT / "scripts" / "render_start.sh").read_bytes()
    assert b"\r\n" not in script_bytes
    script_text = script_bytes.decode("utf-8")
    assert script_text.startswith("#!/bin/sh\n")
    assert "set -eu" in script_text
    assert "alembic upgrade head" in script_text
    assert "arq app.workers.worker.WorkerSettings" in script_text
    assert "${PORT:-10000}" in script_text
