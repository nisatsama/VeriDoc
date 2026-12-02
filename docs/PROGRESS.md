# Progress Log — VeriDoc

## Current Status
- **Active Phase**: Milestone 1 Complete (Awaiting Approval for Milestone 2)
- **Branch**: `main`
- **Implemented Code**: Foundation package (`app/`), `pyproject.toml`, `Dockerfile`, `docker-compose.yml`, `/health`, and unit tests (`tests/unit/`).

---

## Milestone History

### Milestone 1 — Project Foundation
- **Status**: Foundation Committed (`5b0ec77`, pushed to `origin/main`); Live Docker Compose Health Unverified
- **Date**: 2026-12-02
- **Commit**: `5b0ec774fa2ca4e55a0e44c0ee1bf58b66c38770` (`5b0ec77`) + follow-up host-port configuration fix
- **Summary**:
  - Resolved Milestone 0 review discrepancies in [API_SPECIFICATION.md](API_SPECIFICATION.md), [DATABASE_DESIGN.md](DATABASE_DESIGN.md), [DEVELOPMENT_ROADMAP.md](DEVELOPMENT_ROADMAP.md), and [DECISIONS.md](DECISIONS.md) (`ADR-011`).
  - Standardized on Python 3.12 (`requires-python = ">=3.12,<3.13"`), created an isolated `.venv` using Python 3.12.10, and pinned dependencies in `pyproject.toml`.
  - Implemented FastAPI app factory (`app/main.py`), Pydantic v2 settings (`app/core/config.py`), structured JSON/console logging (`app/core/logging.py`), standardized error handling (`app/core/exceptions.py`), async SQLAlchemy engine/health probe (`app/db/session.py`), and `GET /health`.
  - Added `Dockerfile` (`python:3.12-slim`), `docker-compose.yml` (`postgres` + `api`), `.env.example`, `.gitignore`, `.dockerignore`, and `docs/TESTING.md`.
  - Updated `docker-compose.yml`, `.env.example`, and `README.md` to make the PostgreSQL host port configurable (`${POSTGRES_PORT:-5434}:5432`, defaulting to `5434` to avoid host port `5432` conflicts) while keeping the internal API connection on `postgres:5432`.
- **Tests & Checks Run**:
  - `pytest`: 14 passed, 0 failed, 0 skipped (unit tests covering settings, logging, error handling, and `/health`).
  - `ruff check app tests` and `ruff format --check app tests`: passed.
  - `docker compose config -q`: passed (`docker-compose.yml` syntax and schema validated).
  - Earlier `docker compose up --build -d` built `veridoc-api` cleanly and pulled `pgvector/pgvector:pg16`, but `veridoc-postgres` failed on host port `5432`. After configuring `POSTGRES_PORT` (`5434`), `docker compose up --build -d` failed to connect to the Docker Desktop daemon (`//./pipe/dockerDesktopLinuxEngine` not found because Docker Desktop is stopped).
- **Known Limitations / Notes**:
  - `GET /health` reports `redis: "not_configured"` until Milestone 5 introduces Redis and the ARQ worker.
  - Live `docker compose up --build -d`, PostgreSQL container health, and live `GET http://localhost:8000/health` remain **unverified** until Docker Desktop is started on the host.

### Milestone 0 — Repository Inspection and Architecture
- **Status**: Completed (Pushed to `origin/main`)
- **Date**: 2026-12-02
- **Commit**: `9fe73cbd0669f4a0a07a3e228827d88d6f487f05` (`9fe73cb`)
- **Summary**:
  - Inspected repository root (`C:\Users\Nisat Sama\VeriDoc`): newly initialized Git repository on `main` with `origin` configured and zero prior commits or source files.
  - Confirmed host environment (`Python 3.14.2` installed; Docker target will pin Python 3.12+ for reproducibility).
  - Finalized modular monolith architecture, database schema (`documents`, `document_chunks`, `ingestion_jobs`, `query_logs`, `evaluation_runs`), REST API contracts (`/api/v1`), engineering decisions (ADRs), and 12-milestone incremental roadmap.
  - Created initial governance and architecture documentation:
    - `AGENTS.md`
    - `README.md`
    - `docs/ARCHITECTURE.md`
    - `docs/DATABASE_DESIGN.md`
    - `docs/API_SPECIFICATION.md`
    - `docs/DEVELOPMENT_ROADMAP.md`
    - `docs/DECISIONS.md`
    - `docs/PROGRESS.md`
- **Tests Run**: Not applicable (documentation-only milestone).
- **Known Limitations / Notes**:
  - `docs/TESTING.md` and `docs/DEPLOYMENT.md` will be introduced in Milestone 1/11 and Milestone 12 respectively once test tooling and deployment configs exist, keeping documentation aligned with actual codebase state.
  - No application code, `.env`, Docker files, or migrations have been created yet (scheduled for Milestones 1–2).

---

## Remaining Milestones
- Milestone 1: Project Foundation
- Milestone 2: Database and Document Management
- Milestone 3: PDF Parsing and Chunking
- Milestone 4: Embeddings and Vector Storage
- Milestone 5: Asynchronous Ingestion
- Milestone 6: Hybrid Retrieval
- Milestone 7: LLM Generation
- Milestone 8: Citation Verification and Abstention
- Milestone 9: Evaluation Framework
- Milestone 10: Streamlit Frontend
- Milestone 11: Integration, Security and Reliability
- Milestone 12: Deployment and Final Documentation
