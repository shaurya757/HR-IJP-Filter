# STACK.md — Technology Stack

## Language & Runtime
- **Language:** Python 3.14 (`.python-version`)
- **Package Manager:** `uv` (Astral) — fast, deterministic, with `uv.lock`
- **ASGI Server:** Uvicorn >=0.51.0

## Web Framework
- **FastAPI** >=0.139.0 — async-capable, auto-generates OpenAPI docs at `/docs`
- **Pydantic** — request/response validation (models in `src/hr_ijp_filter/models.py`)

## Database
- **PostgreSQL 17** via `paradedb/paradedb:latest-pg17` (Docker image)
- **psycopg[binary]** >=3.3.4 — sync client, connection-per-call (no pool)
- **ParadeDB extensions:** `pg_search` (BM25 full-text search via `paradedb.score()`), `vector` (pgvector-style cosine distance `<=>`)
- Schema auto-created on first use via `_ensure_schema()`

## AI / ML
- **OpenAI Python SDK** >=2.45.0 — LLM calls routed through **OpenRouter** (configurable base URL)
- **sentence-transformers** >=5.6.0 — local embedding model (`BAAI/bge-small-en-v1.5`, 384 dims)
- **Torch** (CPU) — sentence-transformers dependency, deterministic seed (42)

## Document Processing
- **PyMuPDF** >=1.28.0 — PDF text extraction (`get_text(sort=True)`) and OCR bridge (`get_textpage_ocr`)
- **Tesseract OCR** — installed in Docker image (`tesseract-ocr` apt package), full-page OCR at 300 DPI for scanned/textless pages
- **MarkItDown[docx]** >=0.1.6 — DOCX to markdown conversion

## Infrastructure
- **Docker Compose** — `db` (ParadeDB Postgres) and `app` (FastAPI) services
- **Dockerfile** — multi-stage-ish: python:3.14-slim base + uv + tesseract-ocr
- No orchestrator (single-process Uvicorn)

## Dev Dependencies
- **pytest** >=9.1.1 — test runner (config in `pyproject.toml`, `pythonpath = ["."]`)
