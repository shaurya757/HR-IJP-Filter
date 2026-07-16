# Resume Ingestion Pipeline — Design

**Date:** 2026-07-14
**Status:** Approved (pending user review)

## Goal

Ingest resumes as PDF/DOCX files (single or bulk via API), convert them to markdown, split them rule-based into canonical subsections, and store them in Postgres — ready for the future rule-based matcher (objective sections) and pgvector semantic search (fuzzy sections). No LLM anywhere in this pipeline.

## Out of scope (deliberate)

- ~~OCR~~ — in scope after all: pymupdf4llm auto-OCRs pages with no selectable text when an OCR engine is installed; the Docker image bakes in Tesseract. The empty-text failure path remains as backstop (e.g. local dev without Tesseract, or OCR yielding nothing).
- Derived fields (companies list, computed years of experience, location, notice period, salary) — the broader candidate taxonomy is directional; those belong to the matcher/filter stage or application-form metadata, not this build.
- Embeddings / pgvector usage — schema is embedding-ready, no vectors written yet.
- Dedup detection, auth, background job queues — bulk batches (≤20 files) process inline.

## Approach

Files → markdown → preprocess → rule-based section split → Postgres.

- **PDF → markdown:** PyMuPDF via `pymupdf4llm.to_markdown()` (the PyMuPDF markdown layer — layout-aware, handles multi-column resumes, emits real markdown headings). Scanned/image pages are OCR'd automatically when an OCR engine is available — the Docker image installs `tesseract-ocr`, so scanned resumes work in the deployed setup; without an engine (bare local dev) they hit the clean per-file failure path. License note: PyMuPDF is AGPL-3.0; fine for internal tooling, needs a commercial license if this ever ships as a product.
- **DOCX → markdown:** `markitdown` (with its docx extra) — direct DOCX→markdown conversion preserving heading structure.
- Everything downstream (preprocessing, splitting, storage) operates on markdown strings, so both formats converge immediately after conversion.

Rejected: `pdfplumber`/`pypdf` (plain text, loses heading structure markdown gives us), `unstructured`/`docling` (huge ML dependency trees for what a heading dictionary does).

## Components

All new code in `src/hr_ijp_filter/`, following the existing structure (models.py / services or dedicated modules / routes.py). Existing job-posting endpoints untouched.

### `ingestion.py` — file → markdown + preprocessing

- `to_markdown(filename: str, data: bytes) -> str` — dispatch by extension (`.pdf` → pymupdf4llm, `.docx` → markitdown). Raises `IngestionError(reason)` on: unsupported extension, corrupt file, or markdown output with no extractable text after preprocessing (covers scanned PDFs).
- `preprocess(md: str) -> str` — deterministic cleanup applied to all converted markdown:
  - strip image tags and embedded base64 artifacts; keep link text, drop URLs
  - de-hyphenate words broken across line breaks
  - remove repeated per-page headers/footers and standalone page numbers
  - normalize bullets (`•`, `-`, `*` → `- `), collapse 3+ blank lines to one
  - normalize whitespace (tabs, non-breaking spaces, trailing spaces)

### `sections.py` — rule-based splitter

- `split_sections(md: str) -> dict[str, str]` — pure function, markdown in, canonical sections out. Section values remain markdown.
- Heading detection, in priority order: markdown headings (`#`–`####`), bold-only lines (`**Skills**`), then plain short lines (≤5 words) — each matched case-insensitively against a synonym dictionary.
- Canonical keys and synonyms:
  - **Objective — future filter columns, never embedded:**
    - `skills`: skills, technical skills, core competencies, key skills, technologies, tech stack
    - `experience`: experience, work experience, professional experience, employment history, work history, career history
    - `education`: education, academic background, qualifications, academics
    - `certifications`: certifications, certificates, licenses, courses
  - **Fuzzy — future pgvector embedding candidates:**
    - `summary`: summary, professional summary, objective, career objective, profile, about, about me
    - `responsibilities`: responsibilities, roles and responsibilities
    - `achievements`: achievements, accomplishments, awards, honors
    - `header`: implicit — everything before the first recognized heading (name/contact usually)
- Unmatched headings fold their content into the current section (no text is ever dropped). Repeated matches for the same key concatenate.

### `db.py` — Postgres storage

- `psycopg[binary]`, `DATABASE_URL` from env (no default containing credentials; missing var → `ConfigurationError`, reusing the existing exception → 500).
- Startup: `CREATE TABLE IF NOT EXISTS resumes (...)` — no migration tool yet.
- Table `resumes`:
  | column | type |
  |---|---|
  | id | uuid primary key |
  | filename | text |
  | uploaded_at | timestamptz default now() |
  | raw_markdown | text |
  | sections | jsonb |
  | status | text (`ok`) |
- Convention recorded here for later stages: objective section keys → filter logic; fuzzy section keys → embedding vectors (pgvector `CREATE EXTENSION` + a vectors table, later build).
- Functions: `insert_resume(filename, raw_markdown, sections) -> uuid`, `get_resume(id) -> row | None`.

### `routes.py` — endpoints

- `POST /resumes` — multipart upload, 1–20 files, `.pdf`/`.docx`, ≤5 MB each. Per-file isolation: one bad file yields `{filename, status: "failed", reason}` in the response without aborting the batch. Success entries: `{resume_id, filename, status: "ok", sections: [keys found]}`. Returns 422 if zero files, >20 files, or a file exceeds 5 MB.
- `GET /resumes/{id}` — returns stored `{id, filename, uploaded_at, sections, status}`; 404 if unknown.
- Handlers follow the existing pattern: blocking work (conversion, DB) off the event loop (sync handlers / threadpool), errors logged server-side with generic client messages.

## Dockerize everything

- `Dockerfile` — uv-based Python 3.14 slim image running uvicorn; installs `tesseract-ocr` (apt) so pymupdf4llm's automatic OCR works on scanned resumes.
- `docker-compose.yml` — two services:
  - `db`: `pgvector/pgvector:pg17`, named volume, healthcheck (`pg_isready`), credentials via env.
  - `app`: built from Dockerfile, port 8000, `env_file: .env`, `depends_on: db: condition: service_healthy`, `DATABASE_URL` pointing at the `db` service.
- Local non-Docker dev still works: `uv run --env-file .env uvicorn main:app --reload` against the compose db (its port published to localhost).
- `.env` gains `DATABASE_URL` (+ postgres credentials consumed by compose). `.env` stays git-ignored.

## New dependencies

`pymupdf4llm` (brings PyMuPDF), `markitdown[docx]`, `psycopg[binary]`. Nothing else.

## Error handling

- Unsupported type / corrupt file / no extractable text → per-file `failed` entry with a short reason; batch continues.
- DB unreachable → 503 with generic detail, logged server-side.
- Missing `DATABASE_URL` → existing `ConfigurationError` path → 500 "server misconfigured".

## Testing

- `test_sections.py` — pure-function tests: markdown-heading resume, bold-heading resume, plain-caps-heading resume, synonym variants, unknown headings folding, content before first heading → `header`.
- `test_ingestion.py` — preprocessing rules (dehyphenation, page-number removal, bullet normalization); PDF and DOCX conversion against tiny fixtures generated in-test with zero extra dependencies (PDF via PyMuPDF's own document-creation API; DOCX hand-assembled with stdlib `zipfile` — a .docx is a zip containing `document.xml`); corrupt-bytes and empty-text failure paths.
- `test_resume_routes.py` — endpoint tests with mocked ingestion/db for the batch semantics (per-file failure isolation, 422 limits).
- DB integration test — runs when `DATABASE_URL` is reachable, skips otherwise (same pattern as the live LLM test): insert → get round-trip.
