# Testing Guide — VeriDoc

This document describes VeriDoc's automated test architecture, isolation guarantees, Windows vs. Linux Docker execution paths, CI workflows, and verification/cleanup procedures.

---

## 1. Prerequisites & Environment Setup

VeriDoc standardizes on **Python 3.12** (`requires-python = ">=3.12,<3.13"`), PostgreSQL 16 with `pgvector`, and Redis 7.

### Local Python 3.12 `.venv` (Windows PowerShell 5.1)

```powershell
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev,frontend]"
```

### Environment Variables

- Never commit `.env` or live API keys. Use [.env.example](../.env.example) as a reference.
- Automated integration tests enforce strict isolation via `VERIDOC_TEST_DATABASE_URL` and `VERIDOC_TEST_REDIS_URL`:
  - `VERIDOC_TEST_DATABASE_URL` **must** point to database name `veridoc_test` (default on host: `postgresql+asyncpg://veridoc:veridoc_dev_password@localhost:5434/veridoc_test`, or inside Docker Compose: `...@postgres:5432/veridoc_test`).
  - `VERIDOC_TEST_REDIS_URL` **must** point to Redis logical DB `15` (default on host: `redis://localhost:6379/15`, or inside Docker Compose: `redis://redis:6379/15`).
  - Refusing any non-test target (`veridoc`, `postgres`, Redis DB `0`, etc.) prevents accidental truncation or `FLUSHDB` against development or adjacent project databases (`5432` ShelfSense, `5433` HookForge).

---

## 2. Test Suite Structure & Markers

`pyproject.toml` configures `pytest` with `asyncio_mode = "auto"`, `--strict-markers`, and three explicit markers:

- `unit`: fast isolated tests requiring no PostgreSQL, Redis, network, or live LLM keys.
- `integration`: tests requiring PostgreSQL (`pgvector` + FTS) and/or Redis/ARQ.
- `model_integration`: subset of `integration` tests that load or download real `BAAI/bge-small-en-v1.5` weights via Hugging Face (`test_hybrid_retrieval_with_real_bge_embeddings_in_postgres` and `test_full_v1_evaluation_with_real_pgvector_fts_and_isolation`).

```text
tests/
├── conftest.py
├── unit/
│   ├── test_abstention.py
│   ├── test_chunker.py
│   ├── test_citation_verification.py
│   ├── test_config.py
│   ├── test_document_validation.py
│   ├── test_embeddings.py
│   ├── test_error_handling.py
│   ├── test_evaluation_dataset.py
│   ├── test_evaluation_metrics.py
│   ├── test_evaluation_runner.py
│   ├── test_frontend_api_client.py
│   ├── test_frontend_workflows.py
│   ├── test_health.py
│   ├── test_ingestion_service.py
│   ├── test_llm.py
│   ├── test_logging.py
│   ├── test_pdf_parser.py
│   ├── test_retrieval.py
│   └── test_security_and_validation.py
└── integration/
    ├── conftest.py
    ├── test_async_ingestion.py
    ├── test_chat_query.py
    ├── test_documents_api.py
    ├── test_e2e_workflow.py
    ├── test_evaluation_pipeline.py
    ├── test_frontend_integration.py
    ├── test_hybrid_retrieval.py
    ├── test_migrations.py
    └── test_vector_storage.py
```

---

## 3. Running Tests on Windows PowerShell 5.1 vs. Linux Docker

### Platform Caveat on Windows (`PyMuPDF` / `fitz`)

`tests/conftest.py` imports `app.main`, which transitively imports `pymupdf` (`fitz`). On Windows hosts missing Microsoft Visual C++ Runtime `msvcp140.dll`, importing `fitz` raises `ImportError: DLL load failed` during full-suite `pytest` collection.

- **Directly verified on Windows host (without `fitz` DLL)**:
  - Ruff lint and format checks across `app`, `frontend`, `tests`, and `migrations`.
  - Isolated frontend API client & Streamlit `AppTest` unit suites (`--noconftest` bypasses root `tests/conftest.py`).
- **Canonical full-suite environment (Linux Docker container)**:
  - Linux containers based on `veridoc-api:latest` (`python:3.12-slim`) include all system libraries needed by `PyMuPDF`, `pgvector`, Redis, ARQ worker execution, and `sentence-transformers`.

### Verified Windows Host Commands (PowerShell 5.1)

```powershell
# Lint & formatting checks
.\.venv\Scripts\ruff.exe check app frontend tests migrations
.\.venv\Scripts\ruff.exe format --check app frontend tests migrations

# Validate Docker Compose configuration
docker compose config -q

# Isolated frontend unit + AppTest suite (works without PyMuPDF / Postgres / Redis)
.\.venv\Scripts\pytest.exe --noconftest tests/unit/test_frontend_api_client.py tests/unit/test_frontend_workflows.py -v
```

### Verified Full-Suite Execution in Ephemeral Linux Docker Container

Start VeriDoc's infrastructure (`docker compose up -d`), clear host `__pycache__` directories before mounting `.py` files read-only into Linux, build a temporary test image from `veridoc-api:latest`, and run `pytest`:

```powershell
# Clear Windows bytecode caches before mounting into Linux
Get-ChildItem -Path app,frontend,tests -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force

# Build temporary test image with dev + frontend test tools (without modifying production containers)
# Dockerfile.test installs pytest==8.3.5 pytest-asyncio==0.25.3 httpx==0.28.1 ruff==0.9.10 streamlit==1.44.1

# Run isolated unit tests (offline)
docker run --rm --network veridoc_default `
  -e HF_HUB_OFFLINE=1 `
  -v "${PWD}/app:/app/app:ro" -v "${PWD}/frontend:/app/frontend:ro" `
  -v "${PWD}/tests:/app/tests:ro" -v "${PWD}/migrations:/app/migrations:ro" `
  -v "${PWD}/evals:/app/evals:ro" -v "${PWD}/pyproject.toml:/app/pyproject.toml:ro" `
  -v "${PWD}/alembic.ini:/app/alembic.ini:ro" `
  veridoc-test-runner:tmp `
  python -m pytest tests/unit -m unit -o cache_dir=/tmp/.pytest_cache -v

# Run deterministic integration tests (PostgreSQL pgvector + Redis 15 + ARQ worker E2E, offline)
docker run --rm --network veridoc_default `
  -e HF_HUB_OFFLINE=1 `
  -e VERIDOC_TEST_DATABASE_URL=postgresql+asyncpg://veridoc:veridoc_dev_password@postgres:5432/veridoc_test `
  -e VERIDOC_TEST_REDIS_URL=redis://redis:6379/15 `
  -e DATABASE_URL=postgresql+asyncpg://veridoc:veridoc_dev_password@postgres:5432/veridoc_test `
  -e REDIS_URL=redis://redis:6379/15 `
  -v "${PWD}/app:/app/app:ro" -v "${PWD}/frontend:/app/frontend:ro" `
  -v "${PWD}/tests:/app/tests:ro" -v "${PWD}/migrations:/app/migrations:ro" `
  -v "${PWD}/evals:/app/evals:ro" -v "${PWD}/pyproject.toml:/app/pyproject.toml:ro" `
  -v "${PWD}/alembic.ini:/app/alembic.ini:ro" `
  veridoc-test-runner:tmp `
  python -m pytest tests/integration -m "integration and not model_integration" -o cache_dir=/tmp/.pytest_cache -v

# Run model integration tests (uses pre-cached veridoc_hf_cache volume or Hugging Face Hub)
docker run --rm --network veridoc_default `
  -e VERIDOC_TEST_DATABASE_URL=postgresql+asyncpg://veridoc:veridoc_dev_password@postgres:5432/veridoc_test `
  -e VERIDOC_TEST_REDIS_URL=redis://redis:6379/15 `
  -e DATABASE_URL=postgresql+asyncpg://veridoc:veridoc_dev_password@postgres:5432/veridoc_test `
  -e REDIS_URL=redis://redis:6379/15 `
  -v "${PWD}/app:/app/app:ro" -v "${PWD}/frontend:/app/frontend:ro" `
  -v "${PWD}/tests:/app/tests:ro" -v "${PWD}/migrations:/app/migrations:ro" `
  -v "${PWD}/evals:/app/evals:ro" -v "${PWD}/pyproject.toml:/app/pyproject.toml:ro" `
  -v "${PWD}/alembic.ini:/app/alembic.ini:ro" `
  -v veridoc_hf_cache:/app/.cache/huggingface `
  veridoc-test-runner:tmp `
  python -m pytest tests/integration -m model_integration -o cache_dir=/tmp/.pytest_cache -v
```

Remove the temporary image after testing:

```powershell
docker rmi veridoc-test-runner:tmp
```

### Linux Host / GitHub Actions Commands

On a native Linux Python 3.12 environment where Visual C++ DLL constraints do not apply and `pgvector` + Redis are reachable:

```bash
pytest tests/unit -m unit -v
HF_HUB_OFFLINE=1 pytest tests/integration -m "integration and not model_integration" -v
pytest tests/integration -m model_integration -v
pytest -v
```

---

## 4. Database Migrations & E2E Workflow Coverage

- **Alembic Migration Round-Trips (`tests/integration/test_migrations.py`)**: Verifies clean `upgrade head` -> `downgrade base` -> `upgrade head` against `veridoc_test`, schema columns, pgvector HNSW index, `query_logs`, `evaluation_runs`, and `veridoc_set_updated_at()` triggers.
- **API-to-Worker E2E Test (`tests/integration/test_e2e_workflow.py`)**: Exercises real PDF upload via FastAPI + `VeriDocAPIClient`, enqueues into Redis DB `15`, starts an in-process `arq.worker.Worker` waiting for an explicit `asyncio.Event` startup readiness signal, waits for `PyMuPDFParser` + `StructureAwareChunker` + deterministic 384-dim embeddings to reach `COMPLETED`, executes an answerable query (`POST /api/v1/chat/query`) and unanswerable abstention query using `MockLLMProvider`, deletes the document (`DELETE /api/v1/documents/{id}`), and verifies zero lingering documents/chunks/jobs/logs/files, plus encrypted/empty PDF failure cleanup.
- **Semantic Scope Clarification**: Citation verification checks deterministic provenance (retrieved chunk membership, document ownership, page-number alignment, normalized substring quote matching). Passing citation checks prove **traceability/provenance**, not logical semantic entailment of generated text.

---

## 5. Mock Provider vs. Live Gemini Testing

- **Automated tests & CI** use `MockLLMProvider` strictly through the `LLMProvider` dependency/factory boundary and **never** make paid or network LLM calls.
- **Evaluation CLI (offline default)**:
  ```powershell
  docker compose exec -T api python -m app.evaluation.cli --dataset-version v1 --top-k 5 --enforce-gates
  ```
- **Live Gemini Evaluation / Manual Q&A Prerequisites**:
  1. Supply a valid `GEMINI_API_KEY` in environment/`.env` (never commit secrets).
  2. Set `LLM_PROVIDER=gemini` (and `GEMINI_MODEL=gemini-2.5-flash`).
  3. For live evaluation runs via CLI, pass both `--provider gemini --confirm-live-llm`. Without `--confirm-live-llm`, the CLI exits before creating any run record.
  4. When `LLM_PROVIDER=gemini` is active without a valid `GEMINI_API_KEY`, `POST /api/v1/chat/query` fails explicitly with HTTP `503` (`LLM_CONFIG_ERROR`) and never falls back silently to `MockLLMProvider`.

---

## 6. Continuous Integration Workflows

- **`.github/workflows/ci.yml`** (runs on push/PR to `main`):
  - Enforces `HF_HUB_OFFLINE=1` with zero Hugging Face downloads or LLM API keys.
  - Runs `ruff check`, `ruff format --check`, `docker compose config -q`, collected pytest marker-parity validation, unit tests (`-m unit`), Alembic `upgrade/downgrade/upgrade` round-trip on `veridoc_test`, and deterministic integration tests (`-m "integration and not model_integration"`) backed by `pgvector/pgvector:pg16` and `redis:7-alpine`.
- **`.github/workflows/model-integration.yml`** (`workflow_dispatch` and weekly schedule):
  - Runs only `-m model_integration` (`BAAI/bge-small-en-v1.5` real embedding tests) with Hugging Face cache support and explicit documentation of outbound Hugging Face download dependencies.

---

## 7. Troubleshooting & Cleanup

- **`Refusing to run destructive integration fixtures against non-test database`**: Verify `VERIDOC_TEST_DATABASE_URL` names database `veridoc_test` and `VERIDOC_TEST_REDIS_URL` uses DB `/15`.
- **`stale __pycache__ ImportMismatchError` inside Linux container**: Delete Windows `__pycache__` folders before running container pytest (`Get-ChildItem -Path app,frontend,tests -Recurse -Directory -Filter __pycache__ | Remove-Item -Recurse -Force`).
- **`PyMuPDF DLL load failed` on Windows host**: Run full pytest inside `veridoc-test-runner:tmp` on Docker Desktop (or install the Microsoft Visual C++ 2015–2022 Redistributable x64 containing `msvcp140.dll` on host).
- **Cleanup**: `tests/integration/conftest.py` truncates all `veridoc_test` tables before/after each integration test; `tests/integration/test_e2e_workflow.py` flushes only Redis DB `15` and writes uploaded PDFs into pytest `tmp_path`. Remove ephemeral Docker test images with `docker rmi veridoc-test-runner:tmp`.
