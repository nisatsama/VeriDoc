# Deployment & Observability — Phase 7

> **Deployment status note**: VeriDoc provides reproducible Docker Compose configurations, migration automation, health probes, structured logging, and Prometheus-compatible metrics. **No live cloud deployment has been executed or verified in this repository.**

## 1. Architecture & Runtime Topology

Services run from shared Docker images (`Dockerfile` for API/worker/migrations, `frontend/Dockerfile` for Streamlit), all executing as non-root user `veridoc`:

- `postgres` (`pgvector/pgvector:pg16`): metadata, chunks, GIN FTS, `pg_trgm`, HNSW vectors, query logs, evaluation runs
- `redis` (`redis:7-alpine`): ARQ job queue, versioned retrieval cache, API rate-limit counters
- `migrate` (prod overlay): one-shot `alembic upgrade head` init service before `api` and `worker` start
- `api` (`uvicorn app.main:app`): FastAPI REST API + probes + `/metrics`
- `worker` (`arq app.workers.worker.WorkerSettings`): async ingestion, NLP enrichment, chunking, embedding
- `frontend` (`streamlit run frontend/app.py`): decoupled UI talking strictly via HTTP `/api/v1`

## 2. Local Development Stack

```bash
cp .env.example .env
docker compose up --build
docker compose exec api alembic upgrade head
```

Endpoints:
- API: `http://localhost:8000` (docs: `/docs`)
- Frontend: `http://localhost:8501`
- Readiness: `GET /health` or `GET /health/ready`
- Liveness: `GET /health/live`
- Metrics: `GET /metrics` (Prometheus `0.0.4` text format)

## 3. Production Overlay (`docker-compose.prod.yml`)

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

Key hardening differences from base `docker-compose.yml`:
- Removes published host ports for `postgres` and `redis` (`!reset []`).
- Enables Redis AOF persistence (`--appendonly yes`).
- Runs `migrate` (`alembic upgrade head`) automatically and waits for `service_completed_successfully`.
- Sets `APP_ENV=production`, `APP_DEBUG=false`, `LOG_FORMAT=json`.
- Defaults `AUTH_ENABLED=true`, `RATE_LIMIT_ENABLED=true`, `METRICS_REQUIRE_AUTH=true`.
- Configures `json-file` log rotation (`max-size` / `max-file`).
- Fails fast if `DATABASE_URL`, `AUTH_API_KEYS`, or `VERIDOC_API_KEY` are unset.

### Required Pre-Deployment Steps Outside Compose
- Terminate TLS at a reverse proxy or ingress (e.g., Caddy, Nginx, ALB, Cloudflare).
- Store `POSTGRES_PASSWORD`, `GEMINI_API_KEY`, `AUTH_API_KEYS`, and `VERIDOC_API_KEY` in a managed secret store (never commit `.env`).
- Configure automated PostgreSQL backups (`pg_dump`) and `veridoc_storage` volume backups.
- Validate `AUTH_API_KEYS` and `CORS_ORIGINS` match your exact production origins.

## 4. Health Probes & Observability

### Probes
| Endpoint | Purpose | Status Codes |
|---|---|---|
| `GET /health/live` | Process event-loop liveness (no DB/Redis calls) | `200` |
| `GET /health` / `GET /health/ready` | Readiness for PostgreSQL and Redis | `200` ok, `503` degraded |

### Metrics (`GET /metrics`)
Zero-dependency in-process registry (`app/core/metrics.py`) exporting Prometheus `0.0.4`:
- `veridoc_http_requests_total{method,route,status_class}`
- `veridoc_http_request_duration_seconds{method,route}` (histogram)
- `veridoc_retrieval_requests_total{mode,cache_hit}`
- `veridoc_retrieval_duration_seconds{mode,cache_hit}` (histogram)
- `veridoc_llm_requests_total{provider,status}`
- `veridoc_llm_duration_seconds{provider}` (histogram)
- `veridoc_llm_tokens_total{provider,kind}`
- `veridoc_documents_uploaded_total`
- `veridoc_errors_total{code}`

Route labels use FastAPI route templates (e.g., `/api/v1/documents/{document_id}`) to prevent unbounded UUID cardinality.

Example Prometheus scrape config:
```yaml
scrape_configs:
  - job_name: veridoc-api
    scrape_interval: 15s
    metrics_path: /metrics
    authorization:
      type: Bearer
      credentials: "<api-key-with-metrics-access>"
    static_configs:
      - targets: ["api:8000"]
```

### Structured Logging & Request Correlation
- `LOG_FORMAT=json` outputs single-line JSON with `timestamp`, `level`, `logger`, `message`, and `context`.
- `RequestIDMiddleware` propagates sanitized `X-Request-ID` across logs, responses, and `500` errors.
- `JsonLogFormatter` and `ConsoleLogFormatter` redact API keys, bearer tokens, DSN passwords, and secret fields.
- `RequestMetricsMiddleware` logs concise request summaries (`method`, `route`, `status_code`, `duration_ms`) without query strings or request bodies.

## 5. Honest Limitations
- **Single-process metrics**: Counters/histograms are stored in-memory per API worker process. Multi-worker deployments require per-instance scraping or a shared collector (e.g., OpenTelemetry/StatsD).
- **No distributed tracing backend wired**: `X-Request-ID` correlates HTTP logs, but OpenTelemetry span export (OTLP/Jaeger/Tempo) is not yet integrated.
- **No external error-tracking SaaS SDK**: e.g., Sentry DSN integration is not included.
- **No live Docker verification on this host**: `docker compose` runtime checks and `docker-compose.prod.yml` execution were not run locally because Docker Desktop is unavailable.
