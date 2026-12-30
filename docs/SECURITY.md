# Security & Production Readiness — Phase 6

This document summarizes the security controls implemented in VeriDoc, configuration knobs, verification status, and known limitations still pending before public production deployment.

## 1. Controls Implemented

| Domain | Implementation | Files |
|---|---|---|
| API-Key Auth & Tenant Namespaces | Opt-in `AUTH_ENABLED=true` supporting `X-API-Key` and `Authorization: Bearer`. Keys parsed into SHA-256 digests (`AUTH_API_KEYS`), checked across all entries via `hmac.compare_digest` (constant-time). Unauthenticated `/health` preserved. | `app/core/auth.py`, `app/api/dependencies.py` |
| Tenant / Owner Isolation | Reversible migration `0008_owner_namespace_isolation` adds nullable `owner_id` to `documents` and `query_logs` and replaces global `ux_documents_checksum` with `ux_documents_owner_checksum` on `(COALESCE(owner_id, '__global__'), checksum)`. Scopes document list/get/status/delete, upload dedup, hybrid retrieval, chat history, and Redis cache `namespace`. | `migrations/versions/0008_add_owner_namespace_columns.py`, `app/repositories/`, `app/services/` |
| Redis Rate Limiting | Fixed-window atomic Redis `INCR`+`EXPIRE` limiter (`veridoc:rl:<bucket>:<sha256_subject>:<window>`), separate API and upload quotas, `429 RATE_LIMITED` + `Retry-After` header, configurable `RATE_LIMIT_FAIL_OPEN`. | `app/core/rate_limit.py`, `app/api/dependencies.py` |
| HTTP Security Headers & CORS | `SecurityHeadersMiddleware` sets `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: no-referrer`, `Permissions-Policy`, and `Cache-Control: no-store` on `/api/*`. CORS uses explicit `cors_allow_methods` and `cors_allow_headers` allowlists. | `app/core/middleware.py`, `app/main.py` |
| Deep Upload Safety | Preserves streaming size/extension/MIME/magic-byte checks (`%PDF-`, `PK\x03\x04`, TXT NUL check) plus DOCX zip-bomb/compression-ratio/entry-count/zip-slip guards (`validate_docx_archive_safety`) and configurable PDF `MAX_PDF_PAGES` cap. | `app/core/security.py`, `app/ingestion/docx_parser.py`, `app/ingestion/pdf_parser.py` |
| Structured Audit Logging | `emit_audit_event()` logs structured events under `veridoc.audit` for denied auth, blocked rate limits, document uploads/deletions, and chat queries, routed through secret-redacting formatters without raw API keys or document bodies. | `app/core/audit.py`, `app/api/v1/` |
| Frontend Auth Support | Optional `VERIDOC_API_KEY` (`SecretStr`) forwarded via `X-API-Key` in `VeriDocAPIClient` when configured. | `frontend/config.py`, `frontend/api_client.py` |
| Startup Posture Warnings | `Settings.security_posture_warnings()` emits warnings at startup if `APP_ENV=production` runs with `APP_DEBUG=true`, auth disabled, rate limiting disabled, or wildcard CORS. | `app/core/config.py`, `app/main.py` |
| Dependency Scanning (CI) | Non-blocking `security-audit` GitHub Actions job running `pip-audit --strict --desc`. | `.github/workflows/ci.yml` |

## 2. Previously Existing Controls Preserved

- Filename sanitization (`sanitize_filename`) and path-traversal guards (`resolve_safe_storage_path`)
- Global `X-Request-ID` propagation including unhandled `500` responses
- Secret/DSN/token redaction in `JsonLogFormatter` and `ConsoleLogFormatter`
- XML `<untrusted_document_chunk>` and `<conversation_history>` prompt-injection delimiters
- Fail-closed `CitationService` provenance verification and 7-rule `EvidenceSufficiencyEvaluator` abstention
- Parameterized SQLAlchemy queries only

## 3. Configuration Reference

| Variable | Default | Notes |
|---|---|---|
| `AUTH_ENABLED` | `false` | Set `true` for API-key enforcement and tenant `owner_id` isolation |
| `AUTH_API_KEYS` | unset | JSON dict `{"tenant_a":"<secret>"}`, JSON list, or CSV `tenant_a:<secret>` |
| `RATE_LIMIT_ENABLED` | `false` | Requires connected Redis |
| `RATE_LIMIT_REQUESTS_PER_MINUTE` | `60` | Per-tenant or per-IP API quota |
| `RATE_LIMIT_UPLOAD_REQUESTS_PER_MINUTE` | `10` | Stricter upload quota |
| `RATE_LIMIT_FAIL_OPEN` | `true` | Set `false` to fail closed during Redis outage |
| `AUDIT_LOG_ENABLED` | `true` | Emits `veridoc.audit` events |
| `MAX_PDF_PAGES` | `500` | Rejects oversized PDFs during parsing |
| `DOCX_MAX_UNCOMPRESSED_BYTES` | `104857600` | 100 MB uncompressed archive ceiling |
| `DOCX_MAX_COMPRESSION_RATIO` | `100` | Zip-bomb ratio guard |
| `DOCX_MAX_ARCHIVE_ENTRIES` | `1000` | Archive member count cap |
| `VERIDOC_API_KEY` | unset | Optional key forwarded by Streamlit frontend |

## 4. Honest Limitations & Deferred Items (Do Not Overclaim)

- **Not yet verified in live PostgreSQL/Redis/Docker**: Migration `0008_owner_namespace_isolation` (`upgrade`/`downgrade`), Redis-backed rate limiting, and live multi-tenant SQL queries were not executed locally because Docker Desktop is unavailable on this host. They are pending GitHub Actions CI.
- **No user-login/RBAC/JWT/OIDC layer yet**: Phase 6 provides API-key authentication and namespace isolation suitable for service-to-service or small multi-tenant deployments; interactive per-user accounts, OIDC, and role hierarchies are not implemented.
- **No TLS termination or external secret manager**: HTTPS termination (reverse proxy/ingress), managed secret stores, and container hardening/observability belong to **Phase 7**.
- **No penetration testing performed**: No third-party penetration test, DAST scan, or load-based DoS test has been run.
- **Evaluation endpoints are shared-read**: `/api/v1/evaluations/results` requires authentication and respects rate limits when enabled, but evaluation runs are not currently tenant-scoped (`owner_id` is on `documents` and `query_logs` only).
- **Rate limiting uses fixed 60-second windows**: Burst traffic across a minute boundary can briefly reach up to `2x` the configured quota.
- **Local `pip-audit` not executed**: Dependency vulnerability scanning is added to GitHub Actions CI (`security-audit`, `continue-on-error: true`).
