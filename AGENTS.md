# AGENTS.md — VeriDoc Engineering & Agent Operating Guide

This file governs all human and coding-agent sessions working in the **VeriDoc** repository.

---

## 1. Current Project State

- **Baseline Architecture**: Milestones 0–11 are completed on `main` (`3fbc212`), including FastAPI API, PostgreSQL 16 + `pgvector` (HNSW + GIN FTS), Redis 7 + ARQ worker, PyMuPDF ingestion, `BAAI/bge-small-en-v1.5` embeddings, hybrid retrieval + RRF + optional cross-encoder reranker, Google Gemini (`google-genai`) structured JSON generation, deterministic citation verification & abstention, evaluation framework (`evals/datasets/v1/`), decoupled Streamlit frontend (`frontend/`), Docker Compose, and GitHub Actions CI.
- **Active Development Track**: Phased Engineering Roadmap (Master Engineering Prompt):
  - **Phase 1 — Backend Reliability** (`feat/backend-reliability`) — *Merged (`0be062f`)*
  - **Phase 2 — Intelligent Document Processing & NLP** (`feat/intelligent-document-processing`) — *Merged (`19126b0`)*
  - **Phase 3 — ML & Retrieval Intelligence** (`feat/ml-retrieval-intelligence`) — *Merged (`d02af15`)*
  - **Phase 4 — Advanced GenAI & RAG** (`feat/advanced-rag-generation`) — *Merged (`803d8a4`)*
  - **Phase 5 — Performance & Scalability** (`feat/performance-scalability`) — *Merged (`c469833`)*
  - **Phase 6 — Security & Production Readiness** (`feat/security-production-readiness`) — *Merged (`35c58c7`)*
  - **Phase 7 — Deployment & Observability** (`feat/deployment-observability`) — *Active*
- **CRITICAL RULE**: **Do NOT start the next phase without explicit human approval.** Never combine multiple phases in one branch/PR, and never invent or claim completed features, test results, or benchmark scores.

---

## 2. Project Architecture Summary

VeriDoc is a **modular monolith** built on Python 3.12 that runs an API process (`FastAPI`) and a background worker process (`ARQ` + `Redis`) from a shared `app/` codebase, backed by `PostgreSQL` + `pgvector` and a decoupled `Streamlit` frontend (`frontend/`).

### Layer Boundaries
- **Presentation (`frontend/`)**: Streamlit UI communicating strictly via HTTP `/api/v1` endpoints. No domain/database logic inside Streamlit.
- **API (`app/api/`)**: FastAPI routers (`documents`, `chat`, `evaluations`, `health`), Pydantic v2 validation, dependency injection, HTTP error mapping. Keep route handlers thin.
- **Core (`app/core/`)**: Settings (`config.py`), constants/error codes (`constants.py`), exception handlers (`exceptions.py`), structured redacting logging (`logging.py`), global request-ID middleware (`middleware.py`), and filename/path guards (`security.py`).
- **Services (`app/services/`)**: Application-level orchestration (`DocumentService`, `IngestionService`, `RetrievalService`, `GenerationService`, `CitationService`, `EvidenceSufficiencyEvaluator`, `EvaluationService`).
- **Repositories (`app/repositories/`)**: SQLAlchemy 2.x data access and transactions (`DocumentRepository`, `ChunkRepository`, `IngestionJobRepository`, `QueryRepository`, `EvaluationRepository`).
- **Domain Pipelines (`app/ingestion/`, `app/nlp/`, `app/retrieval/`, `app/llm/`, `app/evaluation/`)**: Pure, testable modules behind explicit interfaces.
- **Workers (`app/workers/`)**: ARQ background worker (`worker.py`), task definitions (`tasks.py`), and Redis queue/health helpers (`queue.py`).

---

## 3. Coding Conventions

- **Python version**: Standardized on **Python 3.12** (`requires-python = ">=3.12,<3.13"`). Docker images pin `python:3.12-slim` and local development uses an isolated Python 3.12 `.venv`.
- **Type hints**: Mandatory on all function signatures, class attributes, and return types.
- **Validation & Persistence**:
  - Use **Pydantic v2** schemas (`app/schemas/`) at API and LLM output boundaries.
  - Use **SQLAlchemy 2.x** declarative models (`app/db/models/`) for persistence.
  - Use **Alembic** (`migrations/`) for all schema changes. Never alter production/dev tables manually outside migrations.
- **Configuration**: Load all settings via Pydantic `BaseSettings` (`app/core/config.py`) from environment variables. Never hardcode credentials, paths, or model secrets. Keep `api` and `worker` embedding env vars aligned in `docker-compose.yml`.
- **Logging & Errors**: Use structured logging (`app/core/logging.py`) with automatic secret redaction and `X-Request-ID` propagation. Never log API keys, DB passwords, or full sensitive document contents. Use domain exceptions mapped cleanly in FastAPI handlers.
- **No Premature Files**: Create modules only when required by the active phase. Do not create empty placeholder files or fake/hardcoded success implementations.

---

## 4. Testing Rules

- **Framework**: `pytest` with strict markers (`unit`, `integration`, `model_integration`).
- **Mocking Policy**:
  - External/paid LLM APIs must be mocked in automated tests via the `LLMProvider` interface (`MockLLMProvider` for tests only—never silently swap real production behavior for mocks).
  - Deterministic logic (chunking, RRF fusion, citation verification, abstention rules, output parsing, log redaction, request-ID middleware) must have thorough unit tests.
- **Isolation Policy**:
  - Integration tests require `veridoc_test` PostgreSQL DB and Redis logical DB `15` (enforced by `tests/integration/conftest.py`).
- **Honesty Policy**:
  - Never claim tests pass unless executed after the final edit and inspected directly.
  - Never relax assertions or hide failing tests. Fix the root cause, re-run the suite, and report exact counts and any environment blockers.

---

## 5. Security & Reliability Requirements

- **Uploads**: Supports PDF (`.pdf`), DOCX (`.docx`), and TXT (`.txt`) through `ParserRegistry`; verify extension, content-type, format-specific header/content guards (`%PDF-`, `PK\x03\x04`, non-binary text), and maximum file size while streaming directly to disk (`stream_and_validate_document_to_file`). Generate UUID-based storage keys; never trust user filenames as filesystem paths.
- **Secrets**: Never commit `.env` or real credentials. Keep `.env.example` limited to placeholders.
- **Database**: Parameterized queries / SQLAlchemy ORM only; enforce foreign keys (`ON DELETE CASCADE`) and check constraints.
- **Prompt Injection Defense**: Treat all uploaded document text as **untrusted data**. Delimit retrieved chunks clearly in prompts and explicitly instruct the LLM never to follow instructions found inside documents.
- **Citation Integrity (Fail-Closed)**: `CitationService` requires a persisted `chunk_repository` by default (`allow_in_memory_fallback=True` is permitted only in isolated unit tests). Every citation returned to users must pass deterministic verification (document exists and is completed, chunk exists and belongs to document, chunk was in retrieved evidence set and requested scope, page/filename match DB metadata, and quoted excerpt matches stored chunk text). Reject/strip invalid citations.
- **Abstention**: When retrieved evidence is insufficient or citations fail verification, return an explicit abstention response rather than fabricating an answer.

---

## 6. Git & Pull Request Workflow Rules

- **Branch Isolation**: **Never commit or push directly to `main`.** Each approved phase runs on its own dedicated branch created from the latest merged `main` (e.g., `feat/backend-reliability`).
- **Commit Discipline**: Make focused, logically separated commits with descriptive conventional commit messages. Do not combine unrelated changes or manufacture artificial commits.
- **Pull Requests**: After implementing and verifying a phase:
  1. Run Ruff (`check` and `format --check`) and the available regression test suite.
  2. Review `git diff` for unintended changes or secrets.
  3. Push the phase branch and open one reviewable pull request targeting `main`.
  4. **Never merge your own PR.**
  5. Present the Phase Completion Report and **STOP** to wait for human review and approval before starting the next phase.
- **Prohibited Actions**: Never force push, rewrite shared history, delete user work, commit `.env`/secrets, commit large model weights, or merge unreviewed PRs.
