# Development Roadmap — VeriDoc

VeriDoc is built strictly one verified milestone at a time. Each milestone requires tests, documentation updates, a clean commit on `main`, and explicit owner approval before starting the next milestone.

| Milestone | Name | Primary Objective | Status |
|---|---|---|---|
| **0** | Repository Inspection & Architecture | Inspect repo, finalize architecture/DB/API/decisions, write initial docs | **Completed (`9fe73cb`)** |
| **1** | Project Foundation | `pyproject.toml`, FastAPI app, config, logging, error handling, Docker Compose, `/health`, pytest | **Completed (`9bdde24`)** |
| **2** | Database & Document Management | SQLAlchemy models, Alembic migrations, pgvector extension, PDF upload/list/get/delete API | **Completed (`8056c27`)** |
| **3** | PDF Parsing & Chunking | PyMuPDF extractor, empty/corrupt handling, normalization, structure-aware chunker, unit tests | **Completed (`542ae88`)** |
| **4** | Embeddings & Vector Storage | `BAAI/bge-small-en-v1.5` embedder, 384-dim `pgvector` persistence & similarity search | **Completed (`41f99ac`)** |
| **5** | Asynchronous Ingestion | Redis + ARQ worker, background ingestion task, job tracking, safe retries & idempotency | **Completed (`37b3f5a`)** |
| **6** | Hybrid Retrieval | PostgreSQL FTS (`GIN`), pgvector search, RRF fusion, optional cross-encoder reranker | **Completed (`df8cbd8`)** |
| **7** | LLM Generation | `LLMProvider` interface, Gemini integration, untrusted-data prompt design, structured output | **Completed (`8431d05`)** |
| **8** | Citation Verification & Abstention | Deterministic provenance/quote checks, invalid citation rejection, evidence-based abstention | **Completed (`62341a7`)** |
| **9** | Evaluation Framework | Versioned synthetic eval dataset, retrieval/citation/abstention/latency/fact metrics, CLI runner & read-only results API | **Completed (`4317cf2`)** |
| **10** | Streamlit Frontend | Dashboard, Document Library (upload/status/details/delete), Ask Documents (citations/abstention), Read-Only Evaluation Dashboard | **Completed (`348ea61`)** |
| **11** | Testing, Security & Documentation Hardening | Test marker parity, DB/Redis isolation guards, security/validation & frontend error tests, real ARQ worker E2E suite, offline/model CI workflows, testing/API docs | **Completed (Pending Push & Approval)** |
| **12** | Deployment & Final Documentation | Production Docker/cloud setup, managed DB/Redis/storage, deployed E2E verification, final docs | Pending |

---

## Milestone Acceptance Gates

- **Milestone 1**: FastAPI starts locally/in Docker, `/health` responds, Pydantic settings load from `.env`, basic `pytest` suite passes.
- **Milestone 2**: Alembic migrations run cleanly against PostgreSQL + `pgvector`, PDF upload validates file type/size/checksum and persists `documents` + `ingestion_jobs` (`QUEUED`) with `updated_at` maintenance, and list/get/delete work safely (without claiming async worker execution yet).
- **Milestone 3**: PyMuPDF extracts page-numbered text, handles empty/malformed PDFs cleanly, structure-aware chunking preserves `page_number` and `chunk_index` in unit tests.
- **Milestone 4**: `BAAI/bge-small-en-v1.5` generates 384-dim normalized vectors, embeddings persist in `document_chunks`, `ix_document_chunks_embedding_hnsw` vector index is created via Alembic, and cosine similarity queries return ranked results.
- **Milestone 5**: `POST /api/v1/documents/upload` returns `202` immediately; ARQ worker processes queued jobs to `COMPLETED` or `FAILED` with idempotent retries.
- **Milestone 6**: FTS captures exact identifiers (`HR-2026-014`), vector search captures paraphrases, RRF merges and deduplicates results deterministically.
- **Milestone 7**: Grounded prompt produces structured JSON answers with token telemetry; `LLMProvider` is mockable in automated tests.
- **Milestone 8**: Valid citations pass; fabricated document/chunk IDs, wrong pages, unretrieved chunks, or mismatched quotes fail; unsupported queries trigger abstention.
- **Milestone 9**: Benchmark CLI executes reproducibly over `evals/datasets/v1/` (36 cases), persists run/metric telemetry and heartbeat state, enforces quality gates (`5e130cb7-1bdb-4478-bf77-90738936f80f` on synthetic `v1` with `mock` provider; `faithfulness_score=null`), cleans up run fixtures, and exposes read-only `/api/v1/evaluations/results` endpoints.
- **Milestone 10**: Decoupled Streamlit UI (`frontend/` on port `8501`, connected over `/api/v1` to `http://api:8000`) renders live `/health`, PDF upload & bounded status tracking, document library management, scoped Q&A with verified citations/abstention UX (session-scoped chat history; `chat/history` endpoint deferred/absent on backend), and read-only M9 evaluation metrics.
- **Milestone 11**: Collected marker parity across unit/integration suites passes, strict `veridoc_test`/Redis DB `15` isolation guards prevent non-test mutations, security/validation/frontend-error tests pass, true API-to-ARQ-worker E2E workflow passes cleanly (verifying deterministic provenance/quote citation checks rather than semantic entailment), offline CI + manual model-integration workflows pass validation, and `docs/TESTING.md` + `docs/API_SPECIFICATION.md` match the implemented codebase.
- **Milestone 12**: Deployed API, worker, DB, Redis, persistent storage, and Streamlit UI are verified live against real requests.
