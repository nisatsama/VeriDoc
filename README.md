# VeriDoc

**AI-Powered Document Intelligence & Trustworthy Retrieval-Augmented Generation (RAG) Platform**

> [!NOTE]
> **Project Status**: Milestones 0–11 and Engineering Roadmap Phases 1–7 are implemented (Phase 7 pending PR review). See [docs/PROGRESS.md](docs/PROGRESS.md), [docs/SECURITY.md](docs/SECURITY.md), and [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md).

VeriDoc is an asynchronous, citation-enforced document intelligence platform that combines multi-format ingestion (PDF, DOCX, TXT) with lightweight NLP enrichment, PostgreSQL full-text search + `pg_trgm`, `pgvector` semantic retrieval, Reciprocal Rank Fusion (RRF), optional cross-encoder reranking, token-budgeted structured LLM generation, deterministic citation verification, evidence-based abstention, Redis caching, configurable API-key multi-tenant isolation, Prometheus-compatible metrics, and automated evaluation.

---

## The Problem

Basic RAG prototypes frequently fail in real-world document workflows because:
1. **Keyword-only search** misses paraphrased questions (e.g., asking *"When can an employee start taking paid leave?"* when the PDF states *"eligible after twelve months of continuous service"*).
2. **Vector-only search** often misses exact identifiers such as `HR-2026-014`, `Section 4.2.1`, `EMP-1045`, or exact monetary figures.
3. **LLM hallucinations** produce plausible-sounding answers even when the documents contain no supporting evidence.
4. **Unverified citations** display document names or page numbers fabricated by the model.
5. **Synchronous PDF ingestion** blocks HTTP requests, causing timeouts and fragile retries.
6. **Lack of quantitative evaluation** leaves retrieval quality, faithfulness, citation validity, and abstention rates unmeasured.

---

## The VeriDoc Solution

1. **Asynchronous Ingestion Pipeline**: PDFs are validated, SHA-256 hashed, stored safely on disk, recorded in PostgreSQL, and processed asynchronously by an ARQ + Redis background worker using PyMuPDF (`fitz`) and `BAAI/bge-small-en-v1.5` embeddings.
2. **Hybrid Retrieval + RRF**: Combines PostgreSQL `tsvector`/`GIN` full-text search with `pgvector` cosine similarity search using Reciprocal Rank Fusion, with an optional cross-encoder reranker (`cross-encoder/ms-marco-MiniLM-L-6-v2`) evaluated before default enablement.
3. **Evidence-Grounded Structured Generation**: Prompts treat document text strictly as untrusted data and require structured JSON output referencing retrieved chunk IDs.
4. **Deterministic Citation Verification & Abstention**: Every citation is verified against PostgreSQL chunk records and the retrieved evidence set before display. When evidence is insufficient, VeriDoc explicitly abstains instead of guessing.
5. **Evaluation & Benchmarking Framework**: Measures Retrieval (`Recall@k`, `MRR@k`), Citation Integrity (validity rate, invalid citation count), Abstention accuracy, Faithfulness/Relevance, and Latency/Token usage on answerable and unanswerable test sets.

---

## Planned Architecture

```text
Streamlit UI (frontend/)
       │  HTTP /api/v1
       ▼
FastAPI API (app/api/) ──► PostgreSQL + pgvector (metadata, chunks, FTS, vectors, logs)
       │
       │  Enqueue Job (Redis)
       ▼
ARQ Worker (app/workers/) ──► PyMuPDF ──► Structure-Aware Chunker ──► BGE Embeddings ──► PostgreSQL
```

Detailed architectural specifications:
- [System Architecture](docs/ARCHITECTURE.md)
- [Database Design](docs/DATABASE_DESIGN.md)
- [API Specification](docs/API_SPECIFICATION.md)
- [Engineering Decisions](docs/DECISIONS.md)
- [Development Roadmap](docs/DEVELOPMENT_ROADMAP.md)
- [Testing Guide](docs/TESTING.md)
- [Retrieval Intelligence & Evaluation](docs/RETRIEVAL.md)
- [RAG Pipeline & Generation](docs/RAG_PIPELINE.md)
- [Performance & Caching](docs/PERFORMANCE.md)
- [Security & Production Readiness](docs/SECURITY.md)
- [Deployment & Observability](docs/DEPLOYMENT.md)
- [Progress Log](docs/PROGRESS.md)

---

## Planned Technology Stack

| Layer | Technology |
|---|---|
| Language | Python 3.12 (`>=3.12,<3.13`) |
| API Framework | FastAPI + Pydantic v2 |
| ORM & Migrations | SQLAlchemy 2.x + Alembic |
| Database & Vector Store | PostgreSQL 16 + `pgvector` + PostgreSQL FTS (`GIN`) |
| Background Queue | Redis + ARQ |
| PDF Parsing | PyMuPDF (`fitz`) |
| Embeddings | `sentence-transformers` (`BAAI/bge-small-en-v1.5`, 384-dim) |
| Optional Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` (Milestone 6/9 evaluation) |
| LLM Generation | Configurable provider interface (Gemini API primary; mockable for tests) |
| Frontend | Streamlit |
| Testing | `pytest` |
| Containerization | Docker + Docker Compose |
| Evaluation | Versioned `evals/datasets/v1` + deterministic IR/citation/abstention/gate suite |

---

## Local Setup & Running

Milestone 1 provides the FastAPI application foundation, `GET /health` endpoint, Python 3.12 packaging (`pyproject.toml`), and Docker Compose baseline (`postgres` + `api`). Testing instructions are documented in [docs/TESTING.md](docs/TESTING.md).

### Local Python 3.12 Setup
```powershell
cp .env.example .env
& "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe" -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[dev,frontend]"
uvicorn app.main:app --reload
```

### Docker Compose (API + Worker + PostgreSQL with pgvector + Redis)
```bash
cp .env.example .env
docker compose up --build
```
- `postgres` exposes container port `5432` on host port `${POSTGRES_PORT:-5434}` (`5434` by default to avoid colliding with an existing local PostgreSQL instance on `5432`).
- `redis` exposes container port `6379` on host port `${REDIS_PORT:-6379}`.
- `api` connects internally over the Compose network to `postgres:5432` and `redis:6379`, serving HTTP on `http://localhost:8000` (`GET /health` checks both PostgreSQL and Redis).
- `worker` runs `arq app.workers.worker.WorkerSettings`, sharing the `veridoc_storage` volume with `api` and `veridoc_hf_cache` for cached Hugging Face embedding weights.
- Apply database migrations (against host-exposed port `5434`, or inside the `api` container):
  ```powershell
  .\.venv\Scripts\alembic.exe upgrade head
  ```
- If running `uvicorn` or `arq app.workers.worker.WorkerSettings` directly on the host instead of inside Docker, set `DATABASE_URL=postgresql+asyncpg://veridoc:veridoc_dev_password@localhost:5434/veridoc` and `REDIS_URL=redis://localhost:6379/0` in `.env`.

### Embedding Configuration (`BAAI/bge-small-en-v1.5`)
- `EMBEDDING_MODEL_NAME=BAAI/bge-small-en-v1.5` (384-dimensional normalized vectors, `EMBEDDING_DIMENSION=384`).
- `EMBEDDING_QUERY_INSTRUCTION="Represent this sentence for searching relevant passages: "` applies BAAI's asymmetric retrieval prompt to queries while keeping passage embeddings unprefixed.
### LLM Generation Configuration (Gemini)
- Configure `LLM_PROVIDER=gemini`, `GEMINI_API_KEY=<your-api-key>`, and `GEMINI_MODEL=gemini-2.5-flash` in `.env` (never commit `.env` or API keys).
- `POST /api/v1/chat/query` orchestrates hybrid retrieval, untrusted-data prompt framing, Gemini structured JSON generation via `google-genai`, and `query_logs` telemetry persistence; if `GEMINI_API_KEY` is missing, the endpoint fails cleanly with `503 LLM_CONFIG_ERROR` rather than silently falling back to a mock response.
- Automated tests use `MockLLMProvider` behind the `LLMProvider` interface so CI and local `pytest` runs require no live API key.

### Streamlit Frontend (Milestone 10)
- `frontend` (`veridoc-frontend`) runs Streamlit on `http://localhost:8501` and connects internally over Docker DNS to `http://api:8000` (never `localhost` inside containers), exposing `/_stcore/health` and supporting:
  - **Dashboard**: live `/health` (API, PostgreSQL/`pgvector`, Redis) connectivity and document counts.
  - **Document Library**: PDF-only upload with client validation (`<= MAX_UPLOAD_SIZE_MB`, `%PDF-`), library listing/filtering, metadata/error inspection, bounded status tracking (`QUEUED`/`PROCESSING`/`COMPLETED`/`FAILED`), and confirmation-gated deletion.
  - **Ask Documents**: document-scoped or all-completed-documents Q&A (`POST /api/v1/chat/query`), session-only conversation history, deterministically verified citation cards, supporting evidence chunks, and explicit abstention guidance.
  - **Evaluation Dashboard (Read-Only)**: inspects persisted CLI evaluation run summaries (`GET /api/v1/evaluations/results`) without exposing execution triggers or ground-truth answers.
- To run the Streamlit frontend locally against a running backend on `http://localhost:8000`:
  ```powershell
  pip install -e ".[dev,frontend]"
  $env:BACKEND_BASE_URL = "http://localhost:8000"
  .\.venv\Scripts\streamlit.exe run frontend/app.py --server.port 8501
  ```
- Frontend environment variables (documented in [.env.example](.env.example)): `FRONTEND_PORT`, `BACKEND_BASE_URL`, `API_V1_PREFIX`, `REQUEST_TIMEOUT_SECONDS`, `UPLOAD_TIMEOUT_SECONDS`, `STATUS_POLL_INTERVAL_SECONDS`, `STATUS_POLL_MAX_CHECKS`, and `DEFAULT_TOP_K`.
- **Testing & CI**: Automated checks run Ruff (`check` and `format --check`), pytest marker parity validation, offline unit and deterministic integration tests (`.github/workflows/ci.yml` with `HF_HUB_OFFLINE=1` against `veridoc_test` and Redis DB `15`), and scheduled/manual real-BGE model integration tests (`.github/workflows/model-integration.yml`). Full command reference and Windows host vs. Linux Docker instructions live in [docs/TESTING.md](docs/TESTING.md).

### Evaluation Runner (Milestone 9)
- Run reproducible offline evaluation against the verified `evals/datasets/v1/` benchmark (`mock` provider by default):
  ```powershell
  .\.venv\Scripts\python.exe -m app.evaluation.cli --dataset-version v1 --top-k 5 --enforce-gates
  ```
- Live Gemini evaluation requires explicit opt-in (`--provider gemini --confirm-live-llm`); runs persist self-contained historical snapshots in `evaluation_runs` (readable via `GET /api/v1/evaluations/results` and `GET /api/v1/evaluations/results/{run_id}`) and automatically clean up run-owned fixture documents and query logs.

---

## Current Known Limitations

- Optional API-key auth (`AUTH_ENABLED=true`) provides service/tenant namespace isolation, not interactive user accounts, JWT/OIDC, or RBAC.
- TLS termination, managed secret stores, and distributed tracing (OTLP) are external to this repository; no live cloud deployment has been executed or verified.
- Evaluation runs (`/api/v1/evaluations/results`) are shared-read rather than tenant-scoped.
- Scanned image-only PDFs (OCR) remain out of scope and are flagged as empty/unreadable.
- Metrics at `GET /metrics` are in-process per API worker; multi-worker setups should scrape each replica.
- Deterministic citation verification validates provenance and quoted text, **not** logical entailment; semantic faithfulness is evaluated separately (`evals/`).
