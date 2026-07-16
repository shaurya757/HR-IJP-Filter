# CONCERNS.md — Technical Debt, Risks & Concerns

## 🔴 High Severity

### 1. API Key Hardcoded in `.env` (Committed)
**File:** `.env`
**Issue:** The `.env` file contains a live `OPENROUTER_API_KEY` and is tracked in git.
**Risk:** Key exposed in version control history if ever pushed to a remote. The `.gitignore` does exclude `.env`, but since the file was created (likely during development), it may have been staged in the past.
**Recommendation:** Verify `.env` is in `.gitignore` (it is) and has never been committed. Use `git rm --cached .env` if it was accidentally tracked. Rotate the key.

### 2. No Authentication on Any Endpoint
**Issue:** All API endpoints are publicly accessible. No API key, JWT, or session auth.
**Risk:** Anyone who can reach the server can upload resumes, extract keywords, and query the database.
**Recommendation:** Add API key authentication or integrate with an auth provider before production deployment.

## 🟡 Medium Severity

### 3. No Connection Pool
**File:** `src/hr_ijp_filter/db.py:60-61`
**Issue:** `_connect()` creates a new connection per call. No `psycopg_pool` or equivalent.
**Risk:** Under concurrent load, each request opens/closes a DB connection — latency overhead and connection churn.
**Noted:** Comment says "ponytail: connection per call, no pool; add psycopg_pool if throughput matters"

### 4. Database Schema Not Managed (Auto-CREATE)
**File:** `src/hr_ijp_filter/db.py:64-69`
**Issue:** Schema is auto-created on first use via `_ensure_schema()`. No migration system (Alembic, etc.).
**Risk:** Schema changes are implicit — no migration history, no rollback, no staging diff. Adding/dropping columns in production requires manual SQL.
**Noted:** Acceptable at early stage, but needs formal migrations before multi-env deployment.

### 5. Free-Tier LLM Model as Default
**File:** `src/hr_ijp_filter/services.py:44`
**Issue:** Default model is `nvidia/nemotron-3-super-120b-a12b:free` — free tier with ~19s latency, rate-limited.
**Risk:** Unreliable for production: rate limits cause failures, high latency degrades UX, model may be deprecated without notice.
**Noted:** Comment says "free-tier default, slower (~19s) and can rate-limit; set OPENROUTER_MODEL to a paid model if that bites"

### 6. No Structured Logging
**Issue:** Uses `logging.getLogger(__name__)` with default formatting. No structured/JSON logging, no request IDs.
**Risk:** Hard to correlate logs across requests in production. No traceability for debugging.
**Recommendation:** Add structured logging (e.g., `structlog` or JSON formatter) before production.

## 🟢 Low Severity

### 7. No Test Coverage Configuration
**Issue:** No coverage tool configured in `pyproject.toml`. No way to measure test coverage.
**Recommendation:** Add `pytest-cov` and configure `[tool.coverage.run]` in `pyproject.toml`.

### 8. Inline Retry Logic (No Backoff)
**File:** `src/hr_ijp_filter/services.py:46`
**Issue:** Single retry with no exponential backoff or jitter.
**Risk:** Under transient failures, immediate retry may hit the same rate limit or network blip.
**Noted:** Comment says "ponytail: fixed single retry, add backoff only if flaky in practice"

### 9. No HNSW Index on Vector Embeddings
**File:** `src/hr_ijp_filter/db.py:47-49`
**Issue:** Vector search does exact cosine scan — no HNSW or IVFFlat index.
**Risk:** At tens-of-thousands scale, exact scan is fine, but sub-millisecond query times won't hold beyond ~100K rows.
**Noted:** Comment says "exact cosine scan is milliseconds at tens-of-thousands scale"

### 10. README.md Is Empty
**File:** `README.md`
**Issue:** No setup instructions, no API docs, no architecture overview.
**Recommendation:** Populate README with at minimum: setup, run, test commands.

### 11. No Monitoring / Health Endpoint
**Issue:** No `/health` or `/readyz` endpoint for load balancer health checks or monitoring.
**Recommendation:** Add a lightweight health check endpoint.

### 12. LLM Extraction Prompt in Code
**File:** `src/hr_ijp_filter/services.py:7-18`
**Issue:** The `EXTRACTION_PROMPT` is a hardcoded string in Python. No versioning, no prompt management.
**Risk:** Prompt changes require code deployment. No A/B testing path for prompt iterations.
**Recommendation:** Consider externalizing prompts to config or a prompt management system.
