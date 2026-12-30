# API Specification — VeriDoc

All application endpoints are versioned under `/api/v1`, except infrastructure health checks at `/health`. Request and response payloads use JSON (`application/json`) validated via **Pydantic v2**, except file uploads (`multipart/form-data`).

Every HTTP response (including errors) includes a sanitized `X-Request-ID` correlation header: callers may supply a safe value matching `^[A-Za-z0-9._:-]{1,64}$`, otherwise the server generates a 32-character UUID hex ID and propagates it into structured log context.

---

## 1. Error Response Format

All `4xx` and `5xx` errors return a consistent envelope:

```json
{
  "error": {
    "code": "DOCUMENT_NOT_FOUND",
    "message": "Document with ID '...' was not found.",
    "details": null
  }
}
```

Internal stack traces, database connection strings, and API secrets are never returned to clients.

---

## 2. Health Endpoints

### `GET /health`
Checks API liveness and downstream readiness (PostgreSQL and Redis).

- **Response `200 OK`** (all checks healthy) or **`503 Service Unavailable`** (critical dependency down):
```json
{
  "status": "ok",
  "checks": {
    "database": "ok",
    "redis": "ok"
  }
}
```
*(In Milestone 1, before Redis is wired in Milestone 5, Redis may report `"not_configured"` or be checked once Redis is enabled.)*

---

## 3. Document Endpoints (`/api/v1/documents`)

### `POST /api/v1/documents/upload`
Uploads a PDF, DOCX, or TXT document, stores it safely, creates `documents` and `ingestion_jobs` records in `QUEUED` state, and dispatches an asynchronous ARQ ingestion job via Redis (parse → structure detection → optional fault-isolated NLP enrichment → chunking → embedding → PostgreSQL/`pgvector`).

- **Request**: `multipart/form-data` with field `file` (`.pdf`, `.docx`, or `.txt`, format-specific header/content validation, size `<= MAX_UPLOAD_SIZE_MB`).
- **Response `202 Accepted`** (or `201 Created` when synchronous pre-queue step succeeds; standardized on **`202 Accepted`** since ingestion is asynchronous):
```json
{
  "document_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "job_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "filename": "hr_policy_2026.pdf",
  "checksum": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
  "file_size": 245120,
  "status": "QUEUED",
  "created_at": "2026-12-02T09:00:00Z"
}
```
- **Error Responses**:
  - `400 Bad Request` (`INVALID_FILE_TYPE`, `INVALID_PDF_HEADER`, `INVALID_DOCX`, `INVALID_TXT`, `EMPTY_FILE`)
  - `409 Conflict` (`DUPLICATE_DOCUMENT`, includes existing `document_id` in `details`)
  - `413 Content Too Large` (`FILE_TOO_LARGE`)

### `GET /api/v1/documents`
Returns the document library ordered by `created_at DESC`.

- **Query Parameters**: `status` (optional filter), `limit` (default `50`, max `100`), `offset` (default `0`).
- **Response `200 OK`**:
```json
{
  "items": [
    {
      "id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "filename": "hr_policy_2026.pdf",
      "file_size": 245120,
      "content_type": "application/pdf",
      "status": "COMPLETED",
      "page_count": 14,
      "source_format": "pdf",
      "title": "HR Policy 2026",
      "author": null,
      "language": "en",
      "category": "hr_policy",
      "category_confidence": 0.72,
      "summary": "Extractive grounded summary...",
      "keywords": [{"phrase": "annual leave", "score": 0.42}],
      "entities": [{"text": "HR-2026-014", "label": "IDENTIFIER", "count": 2}],
      "structure_metadata": {"section_count": 4, "table_count": 1},
      "nlp_metadata": {"language_confidence": 0.99, "methods": {}, "warnings": []},
      "created_at": "2026-12-02T09:00:00Z",
      "updated_at": "2026-12-02T09:00:04Z"
    }
  ],
  "total": 1
}
```

### `GET /api/v1/documents/{document_id}`
Returns metadata for a single document.

- **Response `200 OK`**: Single document object (same schema as items above).
- **Error `404 Not Found`**: `DOCUMENT_NOT_FOUND`.

### `GET /api/v1/documents/{document_id}/status`
Returns current document status and latest ingestion job state.

- **Response `200 OK`**:
```json
{
  "document_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
  "document_status": "PROCESSING",
  "job_id": "7c9e6679-7425-40de-944b-e07fc1f90ae7",
  "job_status": "PROCESSING",
  "attempts": 1,
  "error_message": null,
  "started_at": "2026-12-02T09:00:01Z",
  "completed_at": null
}
```

### `DELETE /api/v1/documents/{document_id}`
Deletes a document, cascades removal of `document_chunks` and `ingestion_jobs`, and removes the stored PDF file.

- **Response `204 No Content`**
- **Error `404 Not Found`**: `DOCUMENT_NOT_FOUND`

---

## 4. Chat / Query Endpoints (`/api/v1/chat`)

### `POST /api/v1/chat/query`
Answers a natural-language question grounded in completed uploaded documents.

- **Request**:
```json
{
  "question": "When can an employee start taking paid leave?",
  "document_ids": ["3fa85f64-5717-4562-b3fc-2c963f66afa6"],
  "top_k": 5,
  "use_reranker": false
}
```
  - `question`: non-empty string (`min_length=1`, `max_length=2000`).
  - `document_ids`: optional list of UUIDs; if omitted or empty, searches across all `COMPLETED` documents.
  - `top_k`: optional integer (`1..20`, default from config).
  - `use_reranker`: optional boolean (default `false`).
  - `conversation_id`: optional safe session identifier (`^[A-Za-z0-9._:-]{1,64}$`) enabling follow-up history loading and persistence.
  - `retrieval_mode`: optional strategy (`lexical`, `vector`, `hybrid`, `hybrid_rerank`).
  - `categories`, `source_formats`, `languages`, `section_query`: optional metadata-aware retrieval filters.

- **Response `200 OK` (Milestone 8 — Verified Citations & Evidence-Based Abstention)**:
```json
{
  "query_id": "a1b2c3d4-...",
  "question": "When can an employee start taking paid leave?",
  "status": "ANSWERED",
  "answer": "Employees become eligible for paid leave after completing twelve months of continuous service.",
  "sufficiency_explanation": "Directly supported by Section 4.2 of hr_policy_2026.pdf.",
  "abstained": false,
  "abstention_reason": null,
  "citations": [
    {
      "document_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "filename": "hr_policy_2026.pdf",
      "chunk_id": "9f8e7d6c-...",
      "page_number": 3,
      "quoted_text": "Employees are eligible for paid leave after completing twelve months of continuous service."
    }
  ],
  "evidence_references": [
    {
      "document_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "chunk_id": "9f8e7d6c-...",
      "filename": "hr_policy_2026.pdf",
      "page_number": 3,
      "quoted_text": "Employees are eligible for paid leave after completing twelve months of continuous service."
    }
  ],
  "evidence": [
    {
      "chunk_id": "9f8e7d6c-...",
      "document_id": "3fa85f64-5717-4562-b3fc-2c963f66afa6",
      "filename": "hr_policy_2026.pdf",
      "page_number": 3,
      "chunk_index": 0,
      "content": "Employees are eligible for paid leave after completing twelve months of continuous service.",
      "rrf_score": 0.0328
    }
  ],
  "metadata": {
    "request_id": "corr-...",
    "provider": "gemini",
    "model": "gemini-2.5-flash",
    "latency_ms": 420,
    "invalid_citation_count": 0,
    "lexical_hit_count": 1,
    "vector_hit_count": 1,
    "reranked": false,
    "token_usage": {
      "prompt_tokens": 512,
      "completion_tokens": 48,
      "total_tokens": 560,
      "model": "gemini-2.5-flash"
    }
  }
}
```
- **Error Responses**:
  - `404 Not Found` (`DOCUMENT_NOT_FOUND` when any requested UUID in non-empty `document_ids` does not exist; missing IDs included in `details`)
  - `400 Bad Request` (`DOCUMENT_NOT_READY` when one or more explicitly selected `document_ids` exist but are not `COMPLETED`, with non-ready IDs and statuses in `details`; `NO_READY_DOCUMENTS` when `document_ids` is omitted/empty and zero `COMPLETED` documents exist; or `RERANKER_DISABLED` when `use_reranker=true` while `RERANKER_ENABLED=false` on the server)
  - `422 Unprocessable Entity` (`VALIDATION_ERROR`)
  - `502 Bad Gateway` (`LLM_PROVIDER_ERROR` or `LLM_OUTPUT_INVALID`)
  - `503 Service Unavailable` (`LLM_CONFIG_ERROR` when `GEMINI_API_KEY` is missing or authentication fails)
  - `504 Gateway Timeout` (`LLM_TIMEOUT` when upstream LLM call exceeds `LLM_TIMEOUT_SECONDS`)

### `GET /api/v1/chat/history`
Returns paginated persisted Q&A turns from `query_logs`, ordered newest first.

- **Query Parameters**: `conversation_id` (optional safe string filter), `limit` (default `20`, max `100`), `offset` (default `0`).
- **Response `200 OK`**: `{ "items": [...], "total": <int>, "limit": <int>, "offset": <int> }`, where each item contains `query_id`, `request_id`, `conversation_id`, `question`, `answer`, `abstained`, `citations`, `status`, `provider`, `model`, `latency_ms`, and `created_at`.

---

## 5. Evaluation Endpoints (`/api/v1/evaluations`)

> **Design Safety Note**: Evaluation execution runs primarily via CLI (`python -m app.evaluation.cli`). `POST /api/v1/evaluations/run` is intentionally **deferred** until authentication, rate limiting, and concurrency protections are added so unauthenticated HTTP callers cannot trigger unbounded LLM spend or ingestion workloads.

### `GET /api/v1/evaluations/results`
Lists persisted evaluation runs ordered by `created_at DESC` (omitting `sample_results` to keep list payloads compact; supports optional `dataset_version`, `limit` `1..100`, `offset` `>=0`).

- **Response `200 OK`**:
```json
{
  "items": [
    {
      "run_id": "e1f2a3b4-...",
      "dataset_version": "v1",
      "status": "COMPLETED",
      "heartbeat_at": "2026-12-04T09:10:05Z",
      "created_at": "2026-12-04T09:10:00Z",
      "completed_at": "2026-12-04T09:10:05Z",
      "config": {},
      "metrics": {},
      "failure_summary": null
    }
  ],
  "total": 1,
  "limit": 20,
  "offset": 0
}
```

### `GET /api/v1/evaluations/results/{run_id}`
Returns full self-contained details for a single persisted evaluation run, including per-case `sample_results` (remaining complete even after ephemeral fixture documents and eval `query_logs` are deleted).

- **Response `200 OK`**:
```json
{
  "run_id": "e1f2a3b4-...",
  "dataset_version": "v1",
  "status": "COMPLETED",
  "heartbeat_at": "2026-12-04T09:10:05Z",
  "created_at": "2026-12-04T09:10:00Z",
  "completed_at": "2026-12-04T09:10:05Z",
  "config": {},
  "metrics": {},
  "failure_summary": null,
  "sample_results": []
}
```
- **Error Responses**:
  - `404 Not Found` (`NOT_FOUND` when `run_id` does not exist)
  - `422 Unprocessable Entity` (`VALIDATION_ERROR` for invalid UUID or pagination parameters)
