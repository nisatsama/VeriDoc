# Testing Guide — VeriDoc

## 1. Python Environment

VeriDoc standardizes on **Python 3.12** (`requires-python = ">=3.12,<3.13"`) with a project-local virtual environment (`.venv`). Never install project dependencies into the global Python interpreter.

```powershell
# Windows PowerShell setup using Python 3.12
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

---

## 2. Test Structure

```text
tests/
├── conftest.py          # Shared FastAPI app, settings, and TestClient fixtures
├── unit/                # Fast isolated unit tests (no live DB, Redis, or external APIs)
│   ├── test_chunker.py
│   ├── test_citation_verification.py
│   ├── test_config.py
│   ├── test_document_validation.py
│   ├── test_embeddings.py
│   ├── test_error_handling.py
│   ├── test_evaluation_dataset.py
│   ├── test_evaluation_metrics.py
│   ├── test_evaluation_runner.py
│   ├── test_health.py
│   ├── test_ingestion_service.py
│   ├── test_llm.py
│   ├── test_logging.py
│   ├── test_pdf_parser.py
│   ├── test_retrieval.py
│   └── test_abstention.py
└── integration/         # PostgreSQL + pgvector, Redis/ARQ, Alembic, and repository/API tests
    ├── conftest.py
    ├── test_async_ingestion.py
    ├── test_chat_query.py
    ├── test_documents_api.py
    ├── test_evaluation_pipeline.py
    ├── test_hybrid_retrieval.py
    ├── test_migrations.py
    └── test_vector_storage.py
```

---

## 3. Running Tests & Quality Checks

Run unit tests (no database or Redis required):
```powershell
.\.venv\Scripts\pytest.exe tests/unit -m unit
```

Run integration tests (requires running `veridoc-postgres` and `veridoc-redis`; automatically uses `veridoc_test` on `localhost:5434` and Redis DB `15` on `localhost:6379` unless `VERIDOC_TEST_DATABASE_URL` / `VERIDOC_TEST_REDIS_URL` are set):
```powershell
.\.venv\Scripts\pytest.exe tests/integration -m integration
```

Run the full test suite:
```powershell
.\.venv\Scripts\pytest.exe
```

Run lint and formatting checks:
```powershell
.\.venv\Scripts\ruff.exe check app tests migrations
.\.venv\Scripts\ruff.exe format --check app tests migrations
```

---

## 4. Mocking & Verification Rules

- Automated unit tests must run offline without requiring paid LLM keys or live PostgreSQL/Redis services.
- External LLM calls (introduced in Milestone 7) must be mocked only through the `LLMProvider` interface (`MockLLMProvider`), never in production runtime code.
- Never claim tests pass without executing them after the final edit and inspecting exact pass/fail counts.
