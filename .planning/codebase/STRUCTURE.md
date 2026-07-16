# STRUCTURE.md — Directory & File Layout

```
.
├── main.py                          # FastAPI entry point (never edit)
├── pyproject.toml                   # Project metadata, dependencies, pytest config
├── README.md                        # (empty)
├── REFERENCE.md                     # Architecture reference / extension guide
├── .python-version                  # Python 3.14
├── .env                             # Environment variables (gitignored)
├── .gitignore
├── uv.lock                          # Lockfile for uv
├── Dockerfile                       # Production build: uv sync + tesseract-ocr
├── docker-compose.yml               # db (ParadeDB) + app services
│
├── src/
│   └── hr_ijp_filter/               # Main package
│       ├── __init__.py              # Empty
│       ├── models.py                # Pydantic schemas (30 lines)
│       ├── services.py              # LLM extraction business logic (66 lines)
│       ├── routes.py                # FastAPI route definitions (118 lines)
│       ├── ingestion.py             # File→markdown pipeline (113 lines)
│       ├── sections.py              # Rule-based section splitter (71 lines)
│       ├── embeddings.py            # Sentence-transformer embedding (32 lines)
│       └── db.py                    # PostgreSQL storage layer (163 lines)
│
├── tests/
│   ├── test_routes.py               # Job description route unit tests (73 lines)
│   ├── test_resume_routes.py        # Resume upload route unit tests (119 lines)
│   ├── test_services.py             # Service layer unit tests (64 lines)
│   ├── test_models.py               # Pydantic model unit tests (23 lines)
│   ├── test_ingestion.py            # Ingestion pipeline unit tests (228 lines)
│   ├── test_sections.py             # Section splitter unit tests (85 lines)
│   ├── test_embeddings.py           # Real-model embedding tests (gated, 37 lines)
│   ├── test_db_integration.py       # Postgres integration tests (gated, 68 lines)
│   └── test_live.py                 # OpenRouter live check (gated, 37 lines)
│
├── docs/
│   └── superpowers/
│       ├── plans/
│       └── specs/
│
├── .planning/                       # GSD planning artifacts
│   └── codebase/                    # This directory
│
├── .claude/
│   └── settings.local.json
│
├── .superpowers/
│   └── sdd/
│
├── __pycache__/                     # (gitignored)
├── .venv/                           # (gitignored)
└── .pytest_cache/                   # (gitignored)
```

## File naming conventions
- **Source files:** lowercase with underscores (`snake_case.py`)
- **Test files:** `test_<module_name>.py` — mirrors `src/hr_ijp_filter/` module names
- **Config files:** Standard names (`pyproject.toml`, `Dockerfile`, `docker-compose.yml`)

## Module roles
- Each module in `src/hr_ijp_filter/` has a single responsibility
- `models.py` — data schemas only, no business logic
- `services.py` — business logic (currently one function)
- `routes.py` — HTTP concerns only, delegates to services/db
- `ingestion.py` — file parsing pipeline (PDF + DOCX)
- `sections.py` — pure function, no side effects
- `embeddings.py` — model loading + embedding computation
- `db.py` — database operations, schema management
