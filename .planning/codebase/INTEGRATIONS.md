# INTEGRATIONS.md — External Integrations

## OpenRouter (LLM Gateway)
- **Purpose:** Structured keyword extraction from job descriptions
- **Auth:** `OPENROUTER_API_KEY` env var
- **Endpoint:** `https://openrouter.ai/api/v1` (configurable via `OPENROUTER_BASE_URL`)
- **Default Model:** `nvidia/nemotron-3-super-120b-a12b:free` (free tier, ~19s latency, rate-limited)
- **Timeout:** 60s flat (hardcoded in `services.py:36`)
- **Retry:** Single retry on `ValueError` (JSON parse failure)
- **SDK:** OpenAI Python SDK (`chat.completions.parse` with `response_format=JobProfile`)
- **System prompt:** Hardcoded `EXTRACTION_PROMPT` in `services.py:7`

## PostgreSQL / ParadeDB
- **Purpose:** Resume storage, BM25 full-text search, vector similarity search
- **Connection:** `DATABASE_URL` env var, psycopg sync connection (no pool)
- **Extensions:** `pg_search` (BM25 index via `paradedb.score()`), `vector` (cosine distance)
- **Tables:** `resumes` (with generated `search_text` column, BM25 index), `resume_embeddings`
- **Schema:** Auto-created on first connection via `_ensure_schema()` — tracked by module-level `_schema_ready` flag

## Tesseract OCR
- **Purpose:** OCR for scanned/textless PDF pages
- **Installation:** `apt-get install tesseract-ocr` in Docker image
- **Usage:** PyMuPDF `get_textpage_ocr(dpi=300, full=True)` — full-page, deterministic
- **Fallback:** If RuntimeError (no engine), the page is silently skipped

## Sentence-Transformers (Local Model)
- **Purpose:** Text embedding for vector search
- **Model:** `BAAI/bge-small-en-v1.5` (384 dims)
- **Load:** Lazy singleton at module level, loaded once per process
- **Determinism:** `torch.manual_seed(42)`, deterministic cuDNN, per-text encoding (no batching)
