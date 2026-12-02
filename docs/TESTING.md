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
│   ├── test_config.py
│   ├── test_document_validation.py
│   ├── test_embeddings.py
│   ├── test_error_handling.py
│   ├── test_health.py
│   ├── test_logging.py
│   └── test_pdf_parser.py
└── integration/         # PostgreSQL + pgvector, Alembic migrations, and repository/API tests
    ├── conftest.py
    ├── test_documents_api.py
    ├── test_migrations.py
    └── test_vector_storage.py
```

---

## 3. Running Tests & Quality Checks

Run unit tests (no database required):
```powershell
.\.venv\Scripts\pytest.exe tests/unit -m unit
```

Run integration tests (requires running `veridoc-postgres`; automatically creates/migrates `veridoc_test` on `localhost:5434` unless `VERIDOC_TEST_DATABASE_URL` is set):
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
