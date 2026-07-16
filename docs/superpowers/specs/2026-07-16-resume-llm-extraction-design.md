# Resume LLM Extraction + Job Scope — Design

**Date:** 2026-07-16
**Status:** Approved

## Goal

Upgrade resume ingestion from rule-based-only to a three-artifact model per resume:

1. **Raw markdown** — stored as-is; source of truth and re-extraction fuel.
2. **Structured objective profile** (LLM-extracted; skills with aliases, titles, companies, education, certifications, years) — feeds BM25 `search_text`.
3. **LLM-written subjective text** (summary / responsibilities / achievements) — embedded for the vector leg.

Plus a per-batch `job_scope` tag so a batch uploaded for "software" only competes in software matches.

## Decisions already made

- **Approach A — inline, synchronous extraction** inside `POST /resumes`, profile stored as JSONB on `resumes`. **Flagged trade-off (user-requested):** a 20-file batch = 20 LLM calls on a slow free-tier model; the upload request can take minutes. Documented in REFERENCE.md with the upgrade path: move the `extract_resume_profile` call to a background worker. No queue infrastructure now.
- **Flat profile shape** (not per-job structured work history) — everything the matcher needs, one Pydantic model to validate.
- **Failure = store degraded, flag it.** LLM extraction rarely fails; when it does, store raw markdown + rule-based sections with `requires_extraction = true`. Flagged rows stay BM25-searchable via raw objective sections and skip the vector leg. A retry endpoint re-processes them in later batches.
- **BM25 runs on extracted objective data** (not raw text) when a profile exists; raw rule-based sections are the fallback for flagged rows only.
- **Symmetric vector query:** the job description also gets LLM treatment — `JobProfile` gains a `summary` field (added to the existing extraction call, not a new call); the vector leg embeds summary ↔ summary.
- **`job_scope` = hardcoded buckets** in code (`software`, `marketing`, `finance`, …, `all`). `# TODO(handover): scope buckets will be defined by the client — change the JOB_SCOPES constant`. Unknown scope → 422. Default `all` = matches every scope.
- **`ocr_used` flag per resume** — OCR can genuinely cause text inconsistencies; HR/debugging can see which rows came through Tesseract.
- Exact cosine scan stays (no HNSW): HNSW needs a fixed-dims `vector(384)` column, conflicting with the swap-ready untyped column. Milliseconds at tens-of-thousands scale; revisit when the pool outgrows it.

## Out of scope

- Background/async extraction worker (flagged for later, see above).
- Backfill script — dropped by user; re-upload via `POST /resumes` or use the retry endpoint.
- Scope management endpoints (buckets are a code constant until handover).
- LLM re-rank stage (next build).

## Components

### Models (`models.py`)

```python
class ResumeSkill(BaseModel):
    name: str            # canonical, lowercase — "postgresql"
    aliases: list[str]   # ["postgres", "psql"]

class ResumeProfile(BaseModel):
    skills: list[ResumeSkill]
    total_years_experience: float | None
    companies: list[str]
    titles: list[str]
    education: list[str]
    certifications: list[str]
    summary: str                 # LLM-written professional narrative
    responsibilities: list[str]  # normalized bullet statements
    achievements: list[str]
```

- `JobProfile` += `summary: str` (LLM-written digest of the posting; embedded as the vector query).
- `ResumeUploadResult` += `extracted: bool`, `ocr_used: bool`.
- `MatchRequest` += `job_scope: str | None`.

### Services (`services.py`)

`extract_resume_profile(markdown) -> ResumeProfile` — same structured-outputs pattern as `extract_job_profile`: 1 retry, 60s timeout, `ConfigurationError` if no usable endpoint config. Prompt instructs canonical lowercase skill names with aliases, and a recruiter-style summary.

**Dedicated extraction endpoint (user decision):** resume extraction will run against a self-hosted OpenAI-compatible server (IP provided later). Env vars `RESUME_LLM_BASE_URL` / `RESUME_LLM_API_KEY` / `RESUME_LLM_MODEL` route it there when set; until then it falls back to the `OPENROUTER_*` config. JD extraction stays on OpenRouter unconditionally.

**Validation gate ("properly extracted"):** parse success AND (≥1 skill OR non-empty summary). Anything less counts as a failed extraction → degraded store.

### Ingestion (`ingestion.py`)

`to_markdown` also reports whether any page went through OCR (return `(md, ocr_used)`). `split_sections` is kept — it supplies the fallback `search_text` for flagged rows and the header/contact block.

### Storage (`db.py`)

`resumes` table changes (DB is empty post volume-wipe — clean re-init, no migration):

- `job_scope text NOT NULL DEFAULT 'all'`
- `profile jsonb` (NULL until extracted)
- `requires_extraction boolean NOT NULL DEFAULT false`
- `ocr_used boolean NOT NULL DEFAULT false`
- `search_text` becomes an **app-written** plain text column (was DB-generated):
  - extracted → skill names + aliases + titles + companies + education + certifications
  - flagged → concatenated raw objective sections (current behavior)
- BM25 index over `search_text` unchanged. `resume_embeddings` unchanged; section keys are `summary` / `responsibilities` / `achievements`, text sourced from the profile.
- `bm25_search` / `vector_search` gain optional filters: `job_scope` (`WHERE job_scope IN (%s, 'all')`) and `min_years` (`(profile->>'total_years_experience')::float >= %s OR profile IS NULL` — unknown years passes, never knocked out).

### Routes (`routes.py`)

- `POST /resumes` — new form field `job_scope` (default `"all"`, validated against `JOB_SCOPES`). Per-file flow: convert → sections → LLM extract → gate → store → embed. Per-file failure isolation as today; LLM failure is NOT a file failure (degraded store, `extracted: false`).
- `POST /resumes/retry-extraction` — re-runs extraction on rows where `requires_extraction`, updates profile / search_text / embeddings, returns `{attempted, succeeded}`.
- `POST /match` — optional `job_scope` filters both legs; JD `min_years_experience` applied as the Stage-0 hard filter; vector query = JD summary embedding (fallback: raw posting text when caller sends a pre-extracted profile without a summary).

## Error handling

- LLM extraction failure/junk → degraded store + `requires_extraction`, logged; never fails the file.
- Unknown `job_scope` on upload or match → 422.
- Existing conventions hold: 500 misconfig, 502 extraction (JD side), 503 DB unreachable.

## Testing

- Unit (no LLM/DB): validation gate, profile→search_text builder, scope validation, query-build unchanged paths.
- Route tests with mocked `extract_resume_profile` (success, junk-profile, exception → degraded store shape).
- DB integration (skipif `DATABASE_URL`): scope filter, min-years filter incl. NULL-passes, retry-endpoint round trip.
- Live E2E (real data rule): upload real PDFs with a scope, **inspect stored `profile` jsonb + `resume_embeddings` rows in the DB**, run a scoped `/match`, eyeball evidence. Not just green tests.

## Documentation flags (user-requested)

REFERENCE.md must carry:

1. **Sync-extraction trade-off** + upgrade path to background worker (see Decisions).
2. `TODO(handover)` pointer to the `JOB_SCOPES` constant.
