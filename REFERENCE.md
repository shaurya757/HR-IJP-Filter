# HR-IJP-Filter — Architecture Reference

> Write your business logic in `src/`. Never touch `main.py` again.

---

## Project Structure

```
.
├── main.py                         # FastAPI app — routes only (never edit)
├── pyproject.toml                  # Dependencies & project metadata
├── README.md
├── .python-version                 # Python 3.14
├── uv.lock
├── Dockerfile
├── docker-compose.yml
└── src/
    └── hr_ijp_filter/
        ├── __init__.py
        ├── models.py               # Pydantic request/response schemas
        ├── services.py             # Business logic (LLM extraction: job posting + resume)
        ├── routes.py               # FastAPI route definitions
        ├── ingestion.py            # file -> markdown (+auto OCR), preprocessing
        ├── sections.py             # rule-based section splitter
        ├── embeddings.py           # sentence-transformers embedding model (singleton)
        ├── matching.py             # hybrid BM25 + vector search, RRF fusion
        └── db.py                   # Postgres storage (psycopg): resumes, embeddings, search
```

---

## `main.py` — Entry point

```python
app = FastAPI()
app.include_router(router)
```

Creates the FastAPI app and mounts all routes from the router. **Never edit this file again.** To add new routes, add them to `routes.py`. To add new models or services, add them to the respective module and import inside `routes.py`.

---

## `src/hr_ijp_filter/models.py` — Data schemas

`JOB_SCOPES` — module-level `set[str]`, currently `{"all", "finance", "hr", "marketing", "operations", "sales", "software"}`. `"all"` matches every scope filter; every other value must equal one of these exactly (422 otherwise). See the TODO callout below — this set is a placeholder pending the client's real bucket list.

| Model            | Fields               | Type  |
| ---------------- | -------------------- | ----- |
| `jobDescription` | `job_description`    | `str` (1–20000 chars) |
| `Keyword`        | `keyword`, `aliases` | `str`, `list[str]` |
| `ResumeProfile`  | `skills`, `total_years_experience`, `companies`, `titles`, `education`, `certifications`, `summary` | `list[str]` (canonical lowercase), `float \| None`, `list[str]`, `list[str]`, `list[str]`, `list[str]`, `str` (≤150 words, folds in responsibilities/achievements) |
| `JobProfile`     | `must_have`, `nice_to_have`, `min_years_experience`, `education`, `certifications`, `summary` | `list[Keyword]`, `list[Keyword]`, `int \| None`, `list[str]`, `list[str]`, `str` (default `""`) |
| `ResumeUploadResult` | `filename`, `status`, `resume_id`, `sections`, `reason`, `extracted`, `ocr_used` | `str`, `"ok"\|"failed"`, `str \| None`, `list[str] \| None`, `str \| None`, `bool \| None`, `bool \| None` |
| `ResumeUploadResponse` | `results` | `list[ResumeUploadResult]` |
| `MatchResult`    | `resume_id`, `filename`, `fused_score`, `bm25_rank`, `vector_rank`, `matched_keywords` | `str`, `str`, `float`, `int \| None`, `int \| None`, `list[str]` |
| `MatchRequest`   | `job_description`, `job_profile`, `top_k`, `job_scope` | `str \| None`, `JobProfile \| None`, `int` (1–100, default 20), `str \| None` |
| `MatchResponse`  | `results` | `list[MatchResult]` |
| `RetryExtractionResponse` | `attempted`, `succeeded` | `int`, `int` |

`ResumeProfile.summary` is the single field embedded into `resume_embeddings` (resume-side skill aliases were dropped deliberately — the JD-side aliases in the BM25 query cover variant matching, and the lean output contract is ~3.5x faster to generate) (see the data-model paragraph below). `MatchResult.bm25_rank`/`vector_rank` are 1-based ranks within that leg's top-200 pool; `None` means the resume didn't place in that leg.

To add a new model:

```python
class NewModel(BaseModel):
    field_name: str
```

Then import it in `routes.py` and use it as a type annotation on your route handler.

---

## `src/hr_ijp_filter/services.py` — Business logic

| Function                 | Input                          | Output          | Description                        |
| ------------------------ | ------------------------------ | --------------- | ---------------------------------- |
| `extract_job_profile`    | `str` (posting text), optional `OpenAI` client | `JobProfile` | One LLM call via OpenRouter; structured keywords with aliases, experience, education, certifications, and a `summary` digest used as the vector-leg query text. Raises `ExtractionError` after one retry, `ConfigurationError` if `OPENROUTER_API_KEY` is unset. 60s client timeout. |
| `extract_resume_profile` | `str` (resume markdown), optional `OpenAI` client | `ResumeProfile` | One LLM call against the resume-extraction client (see env vars below); structured skills/experience/companies/titles/education/certifications plus `summary`/`responsibilities`/`achievements` (embedded fields). Same retry/error behavior as `extract_job_profile`. |
| `profile_is_usable`      | `ResumeProfile`                | `bool`          | Validation gate: a profile counts as "properly extracted" only if it has at least one skill or a non-empty `summary`; otherwise the caller treats extraction as failed and stores the resume degraded. |

Extends by adding new functions here. Each function should accept typed inputs and return typed outputs. Avoid side effects.

---

## `src/hr_ijp_filter/ingestion.py`, `sections.py` — resume parsing

| Function | Input | Output | Description |
| --- | --- | --- | --- |
| `to_markdown` | filename, file bytes | `tuple[str, bool]` — `(markdown, ocr_used)` | PDF per page: raw text layer via PyMuPDF `get_text(sort=True)`, full-page Tesseract OCR (300 DPI) for textless pages; `ocr_used` is `True` iff any page needed OCR; DOCX via markitdown (`ocr_used` always `False`); preprocesses; raises `IngestionError` |
| `preprocess` | markdown `str` | markdown `str` | dehyphenation, page-number/header/footer removal, bullet + whitespace normalization |
| `split_sections` | markdown `str` | `dict[str, str]` | heading-synonym splitter; objective keys (skills/experience/education/certifications) + fuzzy keys (summary/responsibilities/achievements/header) |

## `src/hr_ijp_filter/db.py` — Postgres storage (psycopg)

| Function | Input | Output | Description |
| --- | --- | --- | --- |
| `insert_resume` | filename, raw markdown, sections, search_text, keyword-only: `job_scope` (default `"all"`), `profile` (`dict \| None`), `requires_extraction` (default `False`), `ocr_used` (default `False`) | `uuid.UUID` | stores a row in the `resumes` table |
| `update_resume_extraction` | `uuid.UUID`, profile `dict`, search_text `str` | `None` | writes a retried extraction back onto an existing row; sets `requires_extraction = false` |
| `resumes_requiring_extraction` | `limit` (default 50) | `list[tuple[uuid.UUID, str]]` | `(id, raw_markdown)` for rows flagged `requires_extraction`, oldest first — feeds `POST /resumes/retry-extraction` |
| `get_resume` | `uuid.UUID` | `dict \| None` | fetches `{id, filename, uploaded_at, sections, status, job_scope, profile, requires_extraction, ocr_used}` |
| `insert_embeddings` | `uuid.UUID`, `list[(section_key, model, dims, vector, text_snapshot)]` | `None` | upserts rows into `resume_embeddings`, one per embedded section |
| `bm25_search` | query `str`, `limit` (default 200), optional `job_scope`, optional `min_years` | `list[tuple[uuid.UUID, float]]` | ParadeDB `@@@` full-text search over `search_text`, ranked by `paradedb.score` |
| `vector_search` | query vector, model name, `limit` (default 200), optional `job_scope`, optional `min_years` | `list[tuple[uuid.UUID, float]]` | nearest-neighbor cosine search over `resume_embeddings`, `MIN()` across a resume's embedded sections |
| `get_search_texts` / `get_filenames` | `list[uuid.UUID]` | `dict[uuid.UUID, str]` | batch lookups used to build match results |

**`job_scope`/`min_years` filter semantics:** both `bm25_search` and `vector_search` accept the same optional filters. `job_scope` matches rows where `resumes.job_scope` equals the given scope or `"all"`. `min_years` filters on `profile->>'total_years_experience'`, but **resumes with no extracted years pass the filter** — an unknown value is treated as meeting any threshold rather than excluding the resume. This is deliberate: a resume that failed extraction (or hasn't been retried yet) shouldn't be silently dropped from every years-gated search.

## `src/hr_ijp_filter/embeddings.py` — embedding model

| Item | Description |
| --- | --- |
| `MODEL_NAME` | `"BAAI/bge-small-en-v1.5"` |
| `DIMS` | `384` |
| `embed(texts: list[str]) -> list[list[float]]` | sentence-transformers, loaded once per process (singleton); normalized embeddings, encoded one text at a time for deterministic output regardless of batch size |

## `src/hr_ijp_filter/matching.py` — hybrid search

| Function | Input | Output | Description |
| --- | --- | --- | --- |
| `build_bm25_query` | `JobProfile` | `str` | ParadeDB query string from `must_have` (boosted `^2`) + `nice_to_have` keywords and their aliases |
| `profile_search_text` | `ResumeProfile` | `str` | BM25 document text built from the extracted profile's skills/titles/companies/education/certifications (summary stays vector-side only) |
| `raw_search_text` | `sections dict[str, str]` | `str` | fallback BM25 text for `requires_extraction` rows — joins the raw objective sections |
| `match` | `JobProfile`, `top_k` (default 20), optional `query_text`, optional `job_scope` | `list[MatchResult]` | runs `bm25_search` and `vector_search` independently, each against a pool of up to 200 candidates (`POOL_LIMIT`), fuses the two rankings with Reciprocal Rank Fusion, returns the top `top_k` |

**Hybrid search in one sentence:** `match` runs a ParadeDB BM25 keyword search and a pgvector cosine-similarity search over the same resume pool, then fuses the two rankings with Reciprocal Rank Fusion (RRF, k=60) so a resume that ranks well on either keyword match or semantic similarity — not necessarily both — still surfaces near the top.

### Data model: three artifacts per resume

Each stored resume carries three distinct artifacts, each serving a different stage of the pipeline:

1. **Raw markdown** (`resumes.raw_markdown`) — the source of truth; the exact text extracted from the uploaded file (with OCR where needed), preprocessed but otherwise unmodified. Never regenerated from anything else.
2. **`profile` jsonb** (`resumes.profile`) — the structured `ResumeProfile` from LLM extraction (skills, experience, companies, titles, education, certifications, summary, responsibilities, achievements). Its objective fields (skills/titles/companies/education/certifications) feed `search_text` for BM25 via `profile_search_text`. `search_text` is **app-written**, not a Postgres generated column — the app decides which text to index based on whether extraction succeeded.
3. **LLM summary** (`summary` inside `profile`, ≤150 words incl. key responsibilities/achievements) — embedded into `resume_embeddings` (one row per section per model) and used for the vector-search leg.

For rows still flagged `requires_extraction` (extraction never succeeded, or hasn't been retried yet), `search_text` falls back to the raw objective sections (`raw_search_text`) instead of the profile — those resumes stay BM25-searchable even with no LLM profile, but are excluded from the vector leg (no embeddings exist for them) until a retry succeeds.

---

## `src/hr_ijp_filter/routes.py` — API routes

### `POST /jobDescription`
- **Request body:** `{"job_description": "..."}`
- **Response:** `JobProfile` JSON (`must_have`/`nice_to_have` keywords with aliases, `min_years_experience`, `education`, `certifications`, `summary` — a 2-4 sentence digest used as the vector-leg query text in `/match`); `502` `{"detail": "keyword extraction failed"}` if the LLM call fails after one retry; `500` `{"detail": "server misconfigured"}` if `OPENROUTER_API_KEY` is unset; `422` for empty or >20000-char input. Real errors are logged server-side, never returned to the caller.
- **Env vars:** `OPENROUTER_API_KEY` (required), `OPENROUTER_MODEL` (default `nvidia/nemotron-3-super-120b-a12b:free` — free but slow and rate-limited; set a paid model for production), `OPENROUTER_BASE_URL` (default `https://openrouter.ai/api/v1`). Job-description extraction always uses these `OPENROUTER_*` vars, regardless of `RESUME_LLM_*` (see `POST /resumes` below).
- **Purpose:** Extracts a structured, resume-matchable profile from a job posting.

### `POST /jobDescription/text`
- **Request body:** raw `text/plain` — paste the posting as-is, no JSON escaping. Use this one from `/docs`.
- **Response / env vars / errors:** same as `POST /jobDescription`; `422` if empty or >20000 chars.
- **Purpose:** Paste-friendly variant of the same extraction (multi-line text breaks the JSON editor in Swagger UI).

### `POST /resumes`
- **Request body:** multipart form, field `files`: 1–20 files, `.pdf`/`.docx`, ≤5 MB each; optional form field `job_scope` (default `"all"`) — must be one of `models.JOB_SCOPES` or `422`.
- **What it does:** for each file — file → markdown (auto-OCR for scans in Docker) → sections → **inline LLM extraction** (`extract_resume_profile`) → Postgres. Extraction runs synchronously, per file, inside the request (see the trade-off callout below).
- **Response:** `{"results": [{filename, status: "ok"|"failed", resume_id?, sections?, reason?, extracted?, ocr_used?}]}`.
  - `extracted`: `true` if the LLM profile was extracted and passed the usability gate (`profile_is_usable`); `false` if extraction failed, raised, or produced an unusable profile — the file is **still stored** with `requires_extraction: true` in that case (degraded, not failed). `None` on `status: "failed"` files (never reached extraction).
  - `ocr_used`: `true` if any page of the file needed Tesseract OCR. `None` on failed files.
  - One bad file doesn't fail the batch; DB errors also surface per-file as `"storage error"` (retry only the failed ones); `422` for 0/>20 files, oversize, or invalid `job_scope`; `500` misconfigured (missing API key — raised, not swallowed).
- **Purpose:** Bulk/single resume ingestion with best-effort structured extraction; the degraded path exists so a single flaky LLM call never loses an upload.

> ⚠️ **Deliberate trade-off — extraction inside the request.** `POST /resumes` calls the
> LLM per file inside the request. Files run concurrently (up to `INGEST_CONCURRENCY`,
> default 4, same knob for the retry endpoint), so a 20-file batch ≈ 5 waves × one
> extraction time — but the HTTP request still blocks until the whole batch is done.
> Fine for an internal tool. **To change later:** move the `extract_resume_profile`
> call in `routes._ingest_one` to a background worker and let `requires_extraction` +
> `POST /resumes/retry-extraction` drive the queue.
>
> 🔧 **TODO(handover):** job-scope buckets are hardcoded in `models.JOB_SCOPES` —
> the client will define the real list; edit that one set.

Known limitations (observed live, accepted): a **non-resume PDF** can pass the usability gate when the LLM writes a non-empty summary about it — the row is BM25-invisible (empty `search_text`) and its lone summary embedding never surfaces in a real top-k, but it does occupy a row; tighten `profile_is_usable` if junk rows accumulate. And if **embedding insertion fails transiently** after a successful extraction, the resume stays BM25-only (`requires_extraction` is false, so the retry endpoint won't re-embed it) — re-upload the file to recover.

### `GET /resumes/{resume_id}/raw`
- **Response:** `text/plain` — the converted resume text exactly as the LLM saw it (post-OCR, post-preprocess). `404` unknown id, `503` db unavailable.
- **Purpose:** Inspect/debug what extraction and BM25 fallback were fed, without querying the DB (`raw_markdown` is deliberately excluded from `GET /resumes/{id}`).

### `POST /resumes/retry-extraction`
- **Request body:** none.
- **What it does:** pulls up to 50 rows flagged `requires_extraction` (oldest first), re-runs `extract_resume_profile` on each, and for the ones that now pass `profile_is_usable` writes the profile + regenerated `search_text` (`update_resume_extraction`) and re-embeds (`_embed_profile`). Rows that fail again stay flagged and are picked up by a later call.
- **Response:** `{"attempted": n, "succeeded": m}` — `n` is the batch size pulled (≤50), `m` is how many were successfully re-extracted.
- **Errors:** `500` `{"detail": "server misconfigured"}` if the resume-extraction client is misconfigured; `503` `{"detail": "database unavailable"}` if Postgres is unreachable.
- **Purpose:** Drains the degraded-extraction queue left behind by `POST /resumes`; call repeatedly (batch of 50) until `attempted` comes back 0.

### `GET /resumes/{resume_id}`
- **Response:** `{id, filename, uploaded_at, sections, status, job_scope, profile, requires_extraction, ocr_used}`; `404` if unknown; `503` if the database is unavailable.

### `POST /match`
- **Request body:** `{"job_description": "...", "top_k"?: 20, "job_scope"?: "software"}` **or** `{"job_profile": {...JobProfile...}, "top_k"?: 20, "job_scope"?: "software"}` — provide **exactly one** of `job_description` / `job_profile` (`422` if both or neither are set). `top_k` is 1–100, default 20. `job_scope` is optional; if given it must be a valid `JOB_SCOPES` value (`422` otherwise).
- **What it does:** if `job_profile` isn't given, extracts one via `extract_job_profile(job_description)` first. Then runs `matching.match`: BM25 search and vector search over the resume pool (see `matching.py` above), each independently, fused with RRF.
- **Response:** `{"results": [{resume_id, filename, fused_score, bm25_rank, vector_rank, matched_keywords}]}`, sorted by `fused_score` descending, at most `top_k` entries.
- **`min_years_experience` as a hard filter:** if the job profile's `min_years_experience` is set, both search legs filter it as a hard cutoff — but per the semantics documented under `db.py` above, resumes with no extracted `total_years_experience` still pass the filter (unknown years never exclude a resume).
- **Errors:** `422` (bad request shape, as above), `500` misconfigured, `502` keyword extraction failed (only relevant when extracting from `job_description`), `503` database unavailable — same conventions as the other endpoints.
- **Purpose:** The actual matching endpoint — rank stored resumes against a job posting or a pre-extracted `JobProfile`.

To add a new route, define a new function decorated with `@router.get(...)` or `@router.post(...)`. Import any new models/services at the top.

---

## How to extend (without touching main.py)

### Add a new model
1. Open `src/hr_ijp_filter/models.py`
2. Add a new `class YourModel(BaseModel): ...`
3. Import it in `routes.py`

### Add a new service / business logic
1. Open `src/hr_ijp_filter/services.py`
2. Write your function
3. Import it in `routes.py` and use it inside a route handler

### Add a new API endpoint
1. Open `src/hr_ijp_filter/routes.py`
2. Add `@router.get("/your-path")` or `@router.post("/your-path")`
3. Add the handler function — import any models/services you need
4. **Done** — `main.py` already includes the router

### Add a new external API / third‑party integration
1. Create `src/hr_ijp_filter/clients.py` (or similar)
2. Write your client class/functions there
3. Import in `routes.py` or `services.py`

### Add a new route module (for large apps)
1. Create `src/hr_ijp_filter/routes_xyz.py`
2. Define `router = APIRouter(prefix="/xyz", tags=["xyz"])` inside it
3. Import and mount in `main.py` with `app.include_router(routes_xyz.router)`
4. This is the one case where you touch `main.py` — but only to add one line

---

## Dependencies

| Package | Version   | Purpose            |
| ------- | --------- | ------------------ |
| fastapi | >=0.139.0 | Web framework      |
| uvicorn | >=0.51.0  | ASGI server        |
| openai  | >=2.45.0  | LLM calls (OpenRouter and/or the self-hosted resume-extraction server) |
| pymupdf | >=1.28.0 | PDF text extraction + Tesseract OCR bridge (pymupdf4llm was removed: its layout engine dropped/truncated content) |
| markitdown[docx] | >=0.1.6 | DOCX → markdown extraction |
| psycopg[binary] | >=3.3.4 | Postgres client for resume storage (ParadeDB `pg_search` + `vector` extensions) |
| sentence-transformers | >=5.6.0 | local embedding model (`BAAI/bge-small-en-v1.5`) for the vector-search leg |

---

## Running

Secrets live in `.env` (git-ignored). Nothing loads it automatically — pass `--env-file` to uv:

```bash
uv run --env-file .env uvicorn main:app --reload   # server
uv run pytest                                      # unit tests (no key needed)
uv run --env-file .env pytest tests/test_live.py -v -s   # live extraction check
```

**Env vars:** `DATABASE_URL` (required for resume endpoints; compose sets it for the app service; local dev: `postgresql://ijp:ijp@localhost:5432/ijp`).

**Resume-extraction LLM routing:** `RESUME_LLM_BASE_URL` / `RESUME_LLM_API_KEY` / `RESUME_LLM_MODEL` — when `RESUME_LLM_BASE_URL` is set, resume extraction (`POST /resumes`, `POST /resumes/retry-extraction`) calls that OpenAI-compatible server instead of OpenRouter (this will be the client's self-hosted box; IP to be provided — set it here once known). `RESUME_LLM_API_KEY` is optional (self-hosted servers often need none). `RESUME_LLM_MODEL` picks the served model, falling back to `OPENROUTER_MODEL` and then the free-tier default if unset. Until `RESUME_LLM_BASE_URL` is set, resume extraction falls back to the same `OPENROUTER_*` client and model as job-description extraction. **Job-description extraction (`POST /jobDescription*`) always uses `OPENROUTER_*` — it never reads `RESUME_LLM_*`.** `RESUME_LLM_TIMEOUT` (seconds, default 60) bounds each extraction call — raise it if long resumes time out on a slow self-hosted model. `INGEST_CONCURRENCY` (default 4) caps how many files extract in parallel per upload/retry batch — raise it if the LLM server has headroom.

```bash
docker compose up -d          # full stack: Postgres (pgvector-ready) + API on :8000
docker compose up -d db       # DB only; then run the app locally with uv
```
