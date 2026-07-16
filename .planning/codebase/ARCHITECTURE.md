# ARCHITECTURE.md — System Architecture

## Pattern
**Monolithic FastAPI application** with layered service architecture:
- Routes layer (HTTP concerns) → Services layer (business logic) → Data layer (storage)

All routes are mounted via a single `APIRouter` in `routes.py`, included in `main.py`.

## Layers

### 1. Entry Point (`main.py`)
Creates the FastAPI app and includes the router. Never edited — all extensions happen in `src/`.

### 2. Routes Layer (`src/hr_ijp_filter/routes.py`)
- HTTP endpoint definitions, request validation, error-to-status-code mapping
- All exceptions caught and translated to HTTP errors (500/502/503/422/404)
- Logging at the route level only (services don't log)
- Config constants: `MAX_FILES=20`, `MAX_FILE_BYTES=5MB`

### 3. Models Layer (`src/hr_ijp_filter/models.py`)
- Pydantic models for request/response serialization
- `JobProfile` — structured LLM output with `must_have`/`nice_to_have` keywords, experience, education, certs
- `ResumeUploadResult` / `ResumeUploadResponse` — upload batch results

### 4. Services Layer (`src/hr_ijp_filter/services.py`)
- `extract_job_profile()` — single LLM call via OpenRouter with structured output
- Custom exceptions: `ConfigurationError`, `ExtractionError`

### 5. Ingestion Pipeline (`src/hr_ijp_filter/ingestion.py`)
- `to_markdown()` — file-type dispatch (PDF/DOCX) → markdown extraction
- `preprocess()` — text cleanup: dehyphenation, page number removal, bullet normalization, header dedup
- PDF routing: text-layer pages via PyMuPDF `get_text(sort=True)`, textless pages via Tesseract OCR
- Custom exception: `IngestionError`

### 6. Section Splitter (`src/hr_ijp_filter/sections.py`)
- Rule-based heading detection using synonym matching (no ML)
- Objective keys: `skills`, `experience`, `education`, `certifications`
- Fuzzy keys: `summary`, `responsibilities`, `achievements`, `header`
- Handles markdown headings, bold lines, and inline ALL-CAPS keywords

### 7. Data Layer (`src/hr_ijp_filter/db.py`)
- Single-file database access with auto schema migration
- `insert_resume()`, `get_resume()`, `insert_embeddings()`
- Search: `bm25_search()` (ParadeDB full-text), `vector_search()` (cosine distance)
- Connection-per-call pattern (no pool)

## Data Flow

### Job Description → Keywords
```
POST /jobDescription (JSON body)
  → routes.py: validate with jobDescription model
  → services.py: extract_job_profile() → OpenAI SDK → OpenRouter API
  → LLM returns structured JobProfile JSON
  → Return JobProfile Pydantic model
```

### Resume Upload → Storage
```
POST /resumes (multipart files)
  → routes.py: validate count/size
  → ingestion.py: to_markdown() → file type dispatch
    → PDF: per-page text extraction or Tesseract OCR
    → DOCX: MarkItDown conversion
  → ingestion.py: preprocess() → text cleanup
  → sections.py: split_sections() → dict of canonical sections
  → db.py: insert_resume() → PostgreSQL
  → Return ResumeUploadResponse
```

### Search Flow
```
BM25: db.bm25_search(query) → resumes table, search_text @@@ query, paradedb.score()
Vector: db.vector_search(qvec, model) → resume_embeddings, embedding <=> qvec, GROUP BY resume_id
```

## Key Design Decisions
- **Sync database** — psycopg sync calls wrapped in `run_in_threadpool` for async routes
- **No connection pool** — single connection per operation (noted as "ponytail" — revisit if throughput matters)
- **No HNSW index** — exact cosine scan sufficient at tens-of-thousands scale (noted in comments)
- **Lazy model loading** — sentence-transformers model loaded once per process (singleton)
- **pymupdf4llm removed** — was dropping content; replaced with deterministic `get_text(sort=True)` + `get_textpage_ocr`
