"""Alembic environment configured for async SQLAlchemy 2.x migrations."""

import asyncio
import ssl
from logging.config import fileConfig

from alembic import context
from app.core.config import get_settings, normalize_postgres_url_for_asyncpg
from app.db.base import Base
from app.db.models import (  # noqa: F401
    Document,
    DocumentChunk,
    EvaluationRun,
    IngestionJob,
    QueryLog,
)
from sqlalchemy import pool
from sqlalchemy.engine import Connection
from sqlalchemy.ext.asyncio import async_engine_from_config

config = context.config

if config.config_file_name is not None:
    fileConfig(config.config_file_name)

target_metadata = Base.metadata


def _get_database_url_and_ssl() -> tuple[str, bool]:
    """Resolve database URL and TLS requirement for Alembic migrations."""
    configured_url = config.get_main_option("sqlalchemy.url")
    if configured_url:
        return normalize_postgres_url_for_asyncpg(configured_url)
    return get_settings().effective_migration_database_url


def run_migrations_offline() -> None:
    """Run migrations in 'offline' mode."""
    url, _ssl_required = _get_database_url_and_ssl()
    context.configure(
        url=url,
        target_metadata=target_metadata,
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


def do_run_migrations(connection: Connection) -> None:
    """Execute migrations within a synchronous connection callback."""
    context.configure(
        connection=connection,
        target_metadata=target_metadata,
        compare_type=True,
    )

    with context.begin_transaction():
        context.run_migrations()


async def run_async_migrations() -> None:
    """Create an async engine and run migrations via run_sync."""
    section = config.get_section(config.config_ini_section, {})
    url, ssl_required = _get_database_url_and_ssl()
    section["sqlalchemy.url"] = url

    connect_args = {"ssl": ssl.create_default_context()} if ssl_required else {}
    connectable = async_engine_from_config(
        section,
        prefix="sqlalchemy.",
        poolclass=pool.NullPool,
        connect_args=connect_args,
    )

    async with connectable.connect() as connection:
        await connection.run_sync(do_run_migrations)

    await connectable.dispose()


def run_migrations_online() -> None:
    """Run migrations in 'online' mode."""
    asyncio.run(run_async_migrations())


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
