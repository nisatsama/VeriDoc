# AGENTS.md — VeriDoc Engineering & Agent Operating Guide

This file governs all human and coding-agent sessions working in the **VeriDoc** repository.

---

## 1. Current Project State

- **Current Milestone**: Milestone 2 — Database and Document Management (Completed; awaiting human approval to start Milestone 3)
- **Next Authorized Milestone**: None until the project owner explicitly approves **Milestone 3 — PDF Parsing and Chunking**.
- **CRITICAL RULE**: **Do NOT proceed to the next milestone without explicit human approval.** Never implement multiple milestones in one run, and never invent or claim completed features, test results, or benchmark scores.

---

## 2. Project Architecture Summary

VeriDoc is a **modular monolith** built on Python 3.12 that runs an API process (`FastAPI`) and a background worker process (`ARQ` + `Redis`) from a shared `app/` codebase, backed by `PostgreSQL` + `pgvector` and a decoupled `Streamlit` frontend (`frontend/`).

### Layer Boundaries
- **Presentation (`frontend/`)**: Streamlit UI communicating strictly via HTTP `/api/v1` endpoints. No domain/database logic inside Streamlit.
- **API (`app/api/`)**: FastAPI routers, request/response Pydantic v2 validation, dependency injection, HTTP error mapping. Keep route handlers thin.
- **Services (`app/services/`)**: Application-level orchestration (`DocumentService`, `IngestionService`, `RetrievalService`, `GenerationService`, `CitationService`, `EvaluationService`).
- **Repositories (`app/repositories/`)**: SQLAlchemy 2.x data access and transactions (`DocumentRepository`, `ChunkRepository`, `QueryRepository`).
- **Domain Pipelines (`app/ingestion/`, `app/retrieval/`, `app/llm/`, `app/evaluation/`)**: Pure, testable modules behind explicit interfaces.
- **Workers (`app/workers/`)**: ARQ background worker and task definitions calling into the service/ingestion layer.

---

## 3. Coding Conventions

- **Python version**: Standardized on **Python 3.12** (`requires-python = ">=3.12,<3.13"`). Docker images pin `python:3.12-slim` and local development uses an isolated Python 3.12 `.venv`.
- **Type hints**: Mandatory on all function signatures, class attributes, and return types.
- **Validation & Persistence**:
  - Use **Pydantic v2** schemas (`app/schemas/`) at API and LLM output boundaries.
  - Use **SQLAlchemy 2.x** declarative models (`app/db/models/`) for persistence.
  - Use **Alembic** (`migrations/`) for all schema changes. Never alter production/dev tables manually outside migrations.
- **Configuration**: Load all settings via Pydantic `BaseSettings` (`app/core/config.py`) from environment variables. Never hardcode credentials, paths, or model secrets.
- **Logging & Errors**: Use structured logging (`app/core/logging.py`). Never log API keys, DB passwords, or full sensitive document contents unnecessarily. Use domain exceptions mapped cleanly in FastAPI handlers.
- **No Premature Files**: Create modules only when required by the active milestone. Do not create empty placeholder files or fake/hardcoded success implementations.

---

## 4. Testing Rules

- **Framework**: `pytest` (unit tests under `tests/unit/`, integration tests under `tests/integration/`).
- **Mocking Policy**:
  - External/paid LLM APIs must be mocked in automated tests via the `LLMProvider` interface (`MockLLMProvider` for tests only—never silently swap real production behavior for mocks).
  - Deterministic logic (chunking, RRF fusion, citation verification, abstention rules, output parsing) must have thorough unit tests.
- **Honesty Policy**:
  - Never claim tests pass unless executed after the final edit and inspected directly.
  - Never relax assertions or hide failing tests. Fix the root cause, re-run the suite, and report exact counts.

---

## 5. Security & Reliability Requirements

- **PDF Uploads**: Accept `.pdf` only; verify extension, content-type, PDF magic bytes (`%PDF-`), and maximum file size. Generate UUID-based storage keys; never trust user filenames as filesystem paths (prevent path traversal). Handle malformed/encrypted/empty PDFs safely.
- **Secrets**: Never commit `.env` or real credentials. Keep `.env.example` limited to placeholders.
- **Database**: Parameterized queries / SQLAlchemy ORM only; enforce foreign keys (`ON DELETE CASCADE`) and check constraints.
- **Prompt Injection Defense**: Treat all uploaded PDF text as **untrusted data**. Delimit retrieved chunks clearly in prompts and explicitly instruct the LLM never to follow instructions found inside documents.
- **Citation Integrity**: Every citation returned to users must pass deterministic verification (document exists, chunk exists and belongs to document, chunk was in retrieved evidence set, page number matches DB metadata, and quoted excerpt matches stored chunk text). Reject/strip invalid citations.
- **Abstention**: When retrieved evidence is insufficient or citations fail verification, return an explicit abstention response rather than fabricating an answer.

---

## 6. Git & Milestone Workflow Rules

- **Primary Branch**: Commit completed, verified milestones directly to `main`. Do not create feature/development branches unless explicitly requested by the owner.
- **Prohibited Actions**: Never force push, reset history, delete user work, commit `.env`/secrets, commit large model weights, or commit broken/untested code.
- **Milestone Loop**:
  1. Inspect `git status`, `git branch`, `git log`, and existing files.
  2. Plan and implement only the approved milestone.
  3. Run tests and lint/format checks.
  4. Review diff and check for secrets or unintended changes.
  5. Update `docs/PROGRESS.md` and affected docs.
  6. Commit to `main` with a conventional commit message.
  7. Present the structured Milestone Report and **STOP** to wait for human approval.
