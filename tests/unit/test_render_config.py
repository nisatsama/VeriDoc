"""Unit tests for Option 1 Render/Neon/B2/Streamlit deployment config and URL normalization."""

from __future__ import annotations

import ssl
from pathlib import Path

import pytest
from app.core.config import Settings, normalize_postgres_url_for_asyncpg
from app.db.session import build_asyncpg_connect_args
from pydantic import ValidationError

_REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.unit
@pytest.mark.parametrize(
    ("raw_url", "expected_url", "expected_ssl"),
    [
        (
            "postgres://u:p@ep-cool-123.us-east-2.aws.neon.tech/neondb?sslmode=require&channel_binding=require",
            "postgresql+asyncpg://u:p@ep-cool-123.us-east-2.aws.neon.tech/neondb",
            True,
        ),
        (
            "postgresql://u:p@dpg-abc.oregon-postgres.render.com/veridoc?ssl=require",
            "postgresql+asyncpg://u:p@dpg-abc.oregon-postgres.render.com/veridoc",
            True,
        ),
        (
            "postgresql+asyncpg://veridoc:secret@localhost:5434/veridoc",
            "postgresql+asyncpg://veridoc:secret@localhost:5434/veridoc",
            False,
        ),
        (
            "postgresql+psycopg://veridoc:secret@localhost:5434/veridoc",
            "postgresql+psycopg://veridoc:secret@localhost:5434/veridoc",
            False,
        ),
    ],
)
def test_neon_and_render_postgres_url_normalization(
    raw_url: str,
    expected_url: str,
    expected_ssl: bool,
) -> None:
    """Strip asyncpg-incompatible sslmode/channel_binding params and detect TLS intent."""
    cleaned, ssl_required = normalize_postgres_url_for_asyncpg(raw_url)
    assert cleaned == expected_url
    assert ssl_required is expected_ssl

    settings = Settings(_env_file=None, database_url=raw_url)  # type: ignore[call-arg,arg-type]
    assert settings.database_url.get_secret_value() == expected_url
    assert settings.effective_database_ssl_required is expected_ssl


@pytest.mark.unit
def test_build_asyncpg_connect_args_sets_ssl_context_when_required() -> None:
    """build_asyncpg_connect_args attaches ssl.SSLContext only when TLS is required."""
    no_ssl = build_asyncpg_connect_args(timeout_seconds=5.0, ssl_required=False)
    assert no_ssl == {"timeout": 5.0}

    with_ssl = build_asyncpg_connect_args(timeout_seconds=5.0, ssl_required=True)
    assert isinstance(with_ssl["ssl"], ssl.SSLContext)


@pytest.mark.unit
def test_settings_prefers_database_direct_url_for_migrations() -> None:
    """Alembic migration helper prefers DATABASE_DIRECT_URL when configured."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        database_url="postgresql://u:p@ep-x-pooler.us-east-2.aws.neon.tech/db?sslmode=require",  # type: ignore[arg-type]
        database_direct_url="postgresql://u:p@ep-x.us-east-2.aws.neon.tech/db?sslmode=require",  # type: ignore[arg-type]
    )
    mig_url, mig_ssl = settings.effective_migration_database_url
    assert "ep-x.us-east-2.aws.neon.tech" in mig_url
    assert "-pooler" not in mig_url
    assert mig_ssl is True


@pytest.mark.unit
def test_settings_still_rejects_non_postgres_urls() -> None:
    """Non-PostgreSQL schemes remain rejected after Render/Neon URL normalization."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, database_url="mysql://user:pass@host/db")  # type: ignore[call-arg,arg-type]


@pytest.mark.unit
def test_option1_render_blueprint_dockerfile_and_start_script() -> None:
    """Verify Option 1 render.yaml uses 1 free service, no paid DB/KV/disk, and slim image."""
    render_yaml = (_REPO_ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "dockerfilePath: ./Dockerfile.render" in render_yaml
    assert "plan: free" in render_yaml
    assert "EMBEDDING_PROVIDER" in render_yaml
    assert "gemini-embedding-001" in render_yaml
    assert "INGESTION_EXECUTION_MODE" in render_yaml
    assert "in_process" in render_yaml
    assert "STORAGE_BACKEND" in render_yaml
    assert "DB_POOL_SIZE" in render_yaml
    assert "DB_MAX_OVERFLOW" in render_yaml
    assert "S3_REGION\n        sync: false" in render_yaml
    assert "\ndatabases:" not in render_yaml
    assert "type: keyvalue" not in render_yaml
    assert "disk:" not in render_yaml
    assert "plan: starter" not in render_yaml
    assert "plan: standard" not in render_yaml
    assert "AIza" not in render_yaml

    df_render = (_REPO_ROOT / "Dockerfile.render").read_text(encoding="utf-8")
    assert ".[s3]" in df_render
    assert "torch" not in df_render.lower().split("#", 1)[-1] or "local-ml" in df_render

    script_bytes = (_REPO_ROOT / "scripts" / "render_start_slim.sh").read_bytes()
    assert b"\r\n" not in script_bytes
    script_text = script_bytes.decode("utf-8")
    assert script_text.startswith("#!/bin/sh\n")
    assert "alembic upgrade head" in script_text
    assert "exec uvicorn app.main:app" in script_text
    assert "${PORT:-10000}" in script_text


@pytest.mark.unit
def test_ci_render_smoke_and_security_audit_configuration() -> None:
    """Verify CI smoke test allows pgvector's numpy dep and pip-audit excludes only editable."""
    ci_yaml = (_REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "for pkg in ('torch', 'sentence_transformers'):" in ci_yaml
    assert "SLIM_RENDER_IMAGE_OK" in ci_yaml
    assert "pip freeze --exclude-editable > /tmp/audit-requirements.txt" in ci_yaml
    assert "pip-audit -r /tmp/audit-requirements.txt --no-deps --strict --desc" in ci_yaml
    assert "continue-on-error: true" not in ci_yaml


@pytest.mark.unit
def test_app_main_and_nlp_modules_do_not_eagerly_import_sklearn() -> None:
    """Verify slim Render image can import app.main without scikit-learn installed."""
    import subprocess
    import sys

    code = (
        "import sys; import app.main; "
        "assert 'sklearn' not in sys.modules, 'sklearn must be lazy-imported'"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
