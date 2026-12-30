# Deploying VeriDoc on Render

> **Deployment status**: This repository is prepared for **Render Blueprint** deployment via [render.yaml](../render.yaml). Because no authenticated Render CLI or dashboard session is available in this environment, **no live Render services have been provisioned or verified yet**. Follow Section 4 below to launch and verify your live deployment.

## 1. Architecture on Render

```text
Browser ──► veridoc-frontend (Render Web Service, Streamlit, Docker, PORT=10000)
                │  HTTPS + X-API-Key
                ▼
            veridoc-api (Render Web Service, Docker, standard 2 GB RAM)
                ├── scripts/render_start.sh:
                │     1. alembic upgrade head  (enables pgvector + pg_trgm, applies 0001..0008)
                │     2. arq app.workers.worker.WorkerSettings  (background ingestion)
                │     3. uvicorn app.main:app --port $PORT      (FastAPI + /health/ready + /metrics)
                ├── Persistent Disk (/app/data):
                │     ├── /app/data/storage   (uploaded PDF/DOCX/TXT files)
                │     └── /app/data/hf_cache  (BAAI/bge-small-en-v1.5 weights)
                ├──► veridoc-db    (Render PostgreSQL 16: pgvector + pg_trgm + GIN FTS)
                └──► veridoc-redis (Render Key Value: Valkey/Redis, ARQ queue, cache, rate limits)
```

### Why `api` and `worker` share one Render Web Service
Render Persistent Disks attach to **only one service**. Because VeriDoc stores uploaded documents on local disk (`STORAGE_DIR`), running `api` and `worker` as separate services without object storage (S3/R2) would cause `PDF_FILE_NOT_FOUND` on ingestion. Co-running both inside `veridoc-api` via `scripts/render_start.sh`:
- Preserves **100%** of Redis + ARQ + PostgreSQL + `pgvector` + hybrid retrieval + RAG.
- Keeps migrations atomic before traffic passes `/health/ready`.
- Uses `standard` (2 GB RAM) because `torch` CPU + `BAAI/bge-small-en-v1.5` + FastAPI + ARQ exceeds 512 MB.

> **Scaling note**: To split `api` and `worker` into independently scaled Render services later, move uploaded file storage from local disk to S3 or Cloudflare R2.

## 2. Production Fixes Made for Render

1. **Database URL scheme normalization** (`app/core/config.py`): Render injects `postgres://...` (or `postgresql://...`). `Settings.validate_database_url` now normalizes both to `postgresql+asyncpg://...` automatically so SQLAlchemy async and Alembic work out of the box.
2. **Dynamic `$PORT` binding** (`Dockerfile`, `frontend/Dockerfile`, `scripts/render_start.sh`): Both Docker services bind and health-check against `${PORT}` instead of hardcoded `8000`/`8501`.
3. **LF line endings for shell scripts** (`.gitattributes`): `scripts/*.sh text eol=lf` prevents Windows CRLF errors on Linux containers.
4. **Render Blueprint** (`render.yaml`): Declares `veridoc-db` (Postgres 16), `veridoc-redis` (Key Value, `noeviction`), `veridoc-api` (with persistent disk at `/app/data`), and `veridoc-frontend`.

## 3. Required Environment Variables (`sync: false`)

| Service | Variable | Example / Where to obtain |
|---|---|---|
| `veridoc-api` | `GEMINI_API_KEY` | Google AI Studio (`https://aistudio.google.com/apikey`) |
| `veridoc-api` | `AUTH_API_KEYS` | JSON dict `{"default":"<strong-random-key>"}` (generate with `python -c "import secrets; print(secrets.token_urlsafe(32))"`) |
| `veridoc-api` | `CORS_ORIGINS` | JSON array matching your deployed frontend URL, e.g. `["https://veridoc-frontend.onrender.com"]` |
| `veridoc-frontend` | `BACKEND_BASE_URL` | Deployed backend URL, e.g. `https://veridoc-api.onrender.com` |
| `veridoc-frontend` | `VERIDOC_API_KEY` | Exact secret value matching a key in `veridoc-api`'s `AUTH_API_KEYS` |

All other variables (`DATABASE_URL`, `REDIS_URL`, `STORAGE_DIR`, `HF_HOME`, embedding/chunking/rate-limit/observability flags) are wired automatically by `render.yaml`.

## 4. Exact Manual Deployment Steps (Render Dashboard)

1. Merge the PR from `deploy/veridoc-render` into `main` (or select branch `deploy/veridoc-render` in Render).
2. Go to **https://dashboard.render.com** → **New +** → **Blueprint**.
3. Connect the `nisatsama/VeriDoc` GitHub repository and select `render.yaml`.
4. Fill in the prompted `sync: false` secrets:
   - `GEMINI_API_KEY`
   - `AUTH_API_KEYS` (e.g. `{"default":"<random-32-byte-secret>"}`)
   - `CORS_ORIGINS` (use `["https://veridoc-frontend.onrender.com"]`, update after deploy if Render appends a suffix)
   - `BACKEND_BASE_URL` (use `https://veridoc-api.onrender.com`, update after deploy if Render appends a suffix)
   - `VERIDOC_API_KEY` (same secret value as inside `AUTH_API_KEYS`)
5. Click **Apply** and wait for `veridoc-db`, `veridoc-redis`, `veridoc-api`, and `veridoc-frontend` to show **Live**.
6. If Render assigned custom subdomains (e.g. `veridoc-api-xxxx.onrender.com`), update `CORS_ORIGINS` and `BACKEND_BASE_URL` to match and trigger a manual redeploy of the updated service.

## 5. Post-Deployment Verification Checklist

Run these against your live Render URLs:

```bash
# 1. Liveness & readiness (database + Redis)
curl -i https://<your-api>.onrender.com/health/live
curl -i https://<your-api>.onrender.com/health/ready

# 2. Verify auth fails closed without key (expect 401)
curl -i https://<your-api>.onrender.com/api/v1/documents

# 3. Verify authenticated API & metrics
curl -i -H "X-API-Key: <your-key>" https://<your-api>.onrender.com/api/v1/documents
curl -i -H "X-API-Key: <your-key>" https://<your-api>.onrender.com/metrics

# 4. Verify PostgreSQL extensions via Render DB Info -> psql shell
#    CREATE EXTENSION IF NOT EXISTS vector;  (already run by migration 0001)
#    CREATE EXTENSION IF NOT EXISTS pg_trgm; (already run by migration 0006)
#    \dx
```

Open `https://<your-frontend>.onrender.com`, confirm the sidebar shows **API Connected (DB & Redis OK)**, upload a small PDF, wait for status `COMPLETED`, and ask a question verifying grounded citations appear.
