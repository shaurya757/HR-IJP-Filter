# CONVENTIONS.md — Code Style & Patterns

## Language & Formatting
- **Python 3.14** — type hints required, uses `list[str]` over `List[str]`
- Standard indentation: 4 spaces, no tabs

## Naming Conventions
- **Modules/files:** `snake_case.py` (e.g., `ingestion.py`, `test_services.py`)
- **Classes:** `PascalCase` (e.g., `JobProfile`, `ResumeUploadResult`, `IngestionError`)
- **Functions:** `snake_case` (e.g., `extract_job_profile`, `_ensure_schema`)
- **Private functions:** Prefix with `_` (e.g., `_connect()`, `_ocr_page()`, `_vec_literal()`)
- **Constants:** `UPPER_CASE` (e.g., `MAX_FILES = 20`, `MODEL_NAME`, `_OCR_DPI`)
- **Environment variables:** `UPPER_SNAKE_CASE` (e.g., `DATABASE_URL`, `OPENROUTER_API_KEY`)

## Error Handling Pattern
- **Custom exceptions** per domain: `ConfigurationError`, `ExtractionError`, `IngestionError`
- Routes catch all exceptions and translate to HTTP status codes:
  - `ConfigurationError` → 500 "server misconfigured" (no detail leaked)
  - `ExtractionError` / `OpenAIError` → 502 "keyword extraction failed"
  - `OperationalError` (DB) → 503 "database unavailable"
  - `IngestionError` → per-file failure in batch (not HTTP error)
- Logging at route level only via `logger.exception()` — services never log

## Ponytail Comments
A unique convention: comments prefixed with `# ponytail:` mark **intentional non-optimal decisions** that are acceptable for the current scale. They explain:
- What is the shortcut? (e.g., no connection pool)
- When to revisit? (e.g., "if throughput matters", "if flaky in practice")
- Why it's OK now? (e.g., "exact cosine scan is milliseconds at tens-of-thousands scale")

Examples from codebase:
```python
# ponytail: connection per call, no pool; add psycopg_pool if throughput matters
# ponytail: free-tier default, slower (~19s) and can rate-limit
# ponytail: no HNSW index — exact cosine scan is milliseconds
# ponytail: exact synonym match only; fuzzy heading matching if real resumes miss too often
```

## Module Pattern
- **No class wrappers** (no `class IngestionPipeline:`) — module-level functions with shared module-level state
- **Lazy singletons** for expensive resources:
  ```python
  _MARKITDOWN = MarkItDown(enable_plugins=False)  # module level, built once
  _model = None  # loaded on first call to _get_model()
  _schema_ready = False  # global flag to run CREATE only once
  ```

## Type Hints
- Full type hints on all function signatures
- `| None` syntax (Python 3.10+) over `Optional[x]`
- Pydantic models use `Field()` for validation constraints

## Import Style
- Standard library imports first, then third-party, then local
- Local imports use absolute paths: `from src.hr_ijp_filter.models import JobProfile`
- Star imports never used
