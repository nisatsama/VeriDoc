#!/bin/sh
set -eu

# Run Alembic migrations against DATABASE_DIRECT_URL (fallback DATABASE_URL) before serving.
# Single-process Uvicorn + in-process PostgreSQL-backed ingestion dispatcher stays well inside
# Render Free's 512 MB RAM ceiling when PyTorch/sentence-transformers are excluded.
echo "Running Alembic database migrations..."
alembic upgrade head

echo "Starting VeriDoc API (in-process durable ingestion mode) on port ${PORT:-10000}..."
exec uvicorn app.main:app --host 0.0.0.0 --port "${PORT:-10000}"
