# TESTING.md — Testing Patterns

## Framework
- **pytest** >=9.1.1 — configured in `pyproject.toml` with `pythonpath = ["."]`
- No coverage tool configured yet
- Tests live in `tests/` directory, one file per source module

## Test Types

### Unit Tests (6 files, always run)
| File | Module | Count | Approach |
|------|--------|-------|----------|
| `test_routes.py` | `routes` (job desc) | 5 tests | `TestClient` + `monkeypatch` |
| `test_resume_routes.py` | `routes` (resumes) | 7 tests | `TestClient` + `monkeypatch` |
| `test_services.py` | `services` | 5 tests | `MagicMock` client injection |
| `test_models.py` | `models` | 2 tests | Pydantic `model_validate_json` |
| `test_ingestion.py` | `ingestion` | 12 tests | Inline PDF/DOCX generators |
| `test_sections.py` | `sections` | 8 tests | Pure function assertions |
| **Total** | | **39 tests** | |

Run: `uv run pytest`

### Gated / Integration Tests (3 files, env-conditional)
| File | Gate | Purpose |
|------|------|---------|
| `test_embeddings.py` | `RUN_EMBED_TESTS=1` | Real sentence-transformers model — downloads ~130 MB |
| `test_db_integration.py` | `DATABASE_URL` set | Postgres insert/query/BM25/vector |
| `test_live.py` | `OPENROUTER_API_KEY` set | Live OpenRouter call |

Run: `RUN_EMBED_TESTS=1 uv run pytest tests/test_embeddings.py -v`

## Mocking Strategy
- **`monkeypatch`** for route-level tests — replaces imported functions with lambdas:
  ```python
  monkeypatch.setattr("src.hr_ijp_filter.routes.extract_job_profile", lambda text: PROFILE)
  ```
- **`unittest.mock.MagicMock`** for service-level tests — mocks the OpenAI client:
  ```python
  client = MagicMock()
  client.chat.completions.parse.return_value = make_response(PROFILE)
  ```
- **No pytest-mock** — uses built-in `monkeypatch` fixture only

## Test Data Generation
- **PDF/DOCX generators** in `test_ingestion.py`:
  - `make_pdf(text)` — creates in-memory PDF with text layer via PyMuPDF
  - `make_docx(paragraphs)` — creates in-memory DOCX via raw XML + zipfile
  - `make_textless_pdf()` — PDF with only vector graphics (triggers OCR path)
  - `make_mixed_pdf()` — PDF with one text page, one image page
  - `make_styled_pdf()` — realistic resume PDF with fonts and layout

## Test Patterns
- **Explicit function flow** — tests call functions directly, not through routes (e.g., `to_markdown("cv.pdf", make_pdf("..."))`)
- **HTTP tests via TestClient** — uses FastAPI's `TestClient` without `with` statement (module-level `client = TestClient(app)`)
- **Multipart upload tests** — construct `io.BytesIO` with fake file content
- **Determinism checks** — `test_embed_returns_dims_vectors_deterministically()` asserts `pytest.approx` equality
- **No fixture framework** — plain functions with `_happy_mocks(monkeypatch)` helper
