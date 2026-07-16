# Resume LLM Extraction + Job Scope Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Resume ingestion produces three artifacts (raw markdown, LLM-extracted objective profile for BM25, LLM summary text for embeddings) plus a per-batch `job_scope` tag; `/match` filters by scope and min-years.

**Architecture:** Inline synchronous LLM extraction inside `POST /resumes` (Approach A — flagged in docs for later background-worker migration). Extraction failure = degraded store with `requires_extraction=true`, retried via `POST /resumes/retry-extraction`. `search_text` becomes an app-written column: profile-derived when extracted, raw objective sections when flagged. Vector leg embeds LLM summary fields; JD side gains a symmetric `summary`.

**Tech Stack:** FastAPI, Pydantic, openai SDK → OpenRouter structured outputs, psycopg 3, ParadeDB (pg_search BM25 + pgvector), sentence-transformers BGE-small.

## Global Constraints

- **NO GIT OPERATIONS. None.** No add/commit/status/diff/log — anywhere, including subagents. Commit steps are intentionally absent from this plan; the SDD ledger + file snapshots replace them.
- `.env` contains a secret `OPENROUTER_API_KEY` — never read or print it. Load via `uv run --env-file .env`.
- Long-running commands (docker build, compose up, live tests) always get an explicit timeout.
- "Don't just trust the tests — check the actual data": every DB-touching task verifies stored rows with real SELECTs, not just green tests.
- LLM model default: `os.environ.get("OPENROUTER_MODEL") or "nvidia/nemotron-3-super-120b-a12b:free"` (free tier = slow, rate-limited; acceptable).
- Local dev `DATABASE_URL`: `postgresql://ijp:ijp@localhost:5432/ijp`. DB tests are `skipif` without it.
- Test commands: `uv run pytest ...` (unit), `DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run pytest ...` (integration).
- **Schema changed incompatibly** (search_text generated → plain). The DB is empty (volume was wiped last build). Before any DB integration test or E2E: `docker compose down -v && docker compose up -d db` (timeout 120s) to re-init clean. Do NOT run migration ALTERs.
- Ponytail mode: minimal diffs, `ponytail:` comments on deliberate ceilings, no speculative abstraction.

---

### Task 1: Models + JOB_SCOPES constant

**Files:**
- Modify: `src/hr_ijp_filter/models.py`
- Test: `tests/test_models.py`

**Interfaces:**
- Consumes: nothing new.
- Produces (later tasks import all of these from `src.hr_ijp_filter.models`):
  - `JOB_SCOPES: set[str]` — `{"all", "software", "marketing", "finance", "hr", "sales", "operations"}`
  - `class ResumeSkill(BaseModel)`: `name: str`, `aliases: list[str]`
  - `class ResumeProfile(BaseModel)`: `skills: list[ResumeSkill]`, `total_years_experience: float | None`, `companies: list[str]`, `titles: list[str]`, `education: list[str]`, `certifications: list[str]`, `summary: str`, `responsibilities: list[str]`, `achievements: list[str]`
  - `JobProfile.summary: str = ""` (new field, default keeps existing constructions valid)
  - `ResumeUploadResult.extracted: bool | None = None`, `ResumeUploadResult.ocr_used: bool | None = None`
  - `MatchRequest.job_scope: str | None = None`
  - `class RetryExtractionResponse(BaseModel)`: `attempted: int`, `succeeded: int`

- [ ] **Step 1: Write the failing tests** — append to `tests/test_models.py`:

```python
from src.hr_ijp_filter.models import (
    JOB_SCOPES,
    JobProfile,
    MatchRequest,
    ResumeProfile,
    ResumeSkill,
    ResumeUploadResult,
    RetryExtractionResponse,
)


def test_resume_profile_shape():
    p = ResumeProfile(
        skills=[ResumeSkill(name="postgresql", aliases=["postgres", "psql"])],
        total_years_experience=1.5,
        companies=["Credlix"],
        titles=["Software Engineer Intern"],
        education=["B.E. Computer Engineering, Thapar Institute"],
        certifications=[],
        summary="Backend engineer with internship experience.",
        responsibilities=["Built voice-agent framework"],
        achievements=["Top 6 of 50+ teams"],
    )
    assert p.skills[0].aliases == ["postgres", "psql"]
    assert p.total_years_experience == 1.5


def test_job_profile_summary_defaults_empty():
    jp = JobProfile(
        must_have=[], nice_to_have=[], min_years_experience=None,
        education=[], certifications=[],
    )
    assert jp.summary == ""


def test_job_scopes_has_all_bucket():
    assert "all" in JOB_SCOPES
    assert "software" in JOB_SCOPES


def test_match_request_scope_optional():
    assert MatchRequest(job_description="x").job_scope is None


def test_upload_result_new_flags_default_none():
    r = ResumeUploadResult(filename="a.pdf", status="failed")
    assert r.extracted is None and r.ocr_used is None


def test_retry_extraction_response():
    assert RetryExtractionResponse(attempted=3, succeeded=2).succeeded == 2
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_models.py -v`
Expected: FAIL — `ImportError: cannot import name 'JOB_SCOPES'`

- [ ] **Step 3: Implement** — in `src/hr_ijp_filter/models.py`:

Add after the imports:

```python
# TODO(handover): scope buckets will be defined by the client — edit this set only.
JOB_SCOPES = {"all", "software", "marketing", "finance", "hr", "sales", "operations"}
```

Add the new models (below `Keyword`):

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
    summary: str                 # LLM-written professional narrative (embedded)
    responsibilities: list[str]  # normalized bullets (embedded)
    achievements: list[str]      # (embedded)
```

Modify `JobProfile` — add one field:

```python
class JobProfile(BaseModel):
    must_have: list[Keyword]
    nice_to_have: list[Keyword]
    min_years_experience: int | None
    education: list[str]
    certifications: list[str]
    summary: str = ""  # LLM digest of the posting; vector-leg query text
```

Modify `ResumeUploadResult` — add two fields:

```python
class ResumeUploadResult(BaseModel):
    filename: str
    status: str  # "ok" | "failed"
    resume_id: str | None = None
    sections: list[str] | None = None
    reason: str | None = None
    extracted: bool | None = None  # LLM profile stored? None on failed files
    ocr_used: bool | None = None   # any page went through Tesseract?
```

Modify `MatchRequest` — add one field:

```python
class MatchRequest(BaseModel):
    job_description: str | None = None
    job_profile: JobProfile | None = None
    top_k: int = Field(20, ge=1, le=100)
    job_scope: str | None = None  # None = no scope filter
```

Add at the end:

```python
class RetryExtractionResponse(BaseModel):
    attempted: int
    succeeded: int
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_models.py -v`
Expected: PASS (all, including pre-existing tests)

- [ ] **Step 5: Full unit suite still green**

Run: `uv run pytest --timeout=120`
Expected: all pass, same skips as before (DB/embed integration).

---

### Task 2: Resume extraction service + validation gate

**Files:**
- Modify: `src/hr_ijp_filter/services.py`
- Test: `tests/test_services.py`

**Interfaces:**
- Consumes: `ResumeProfile`, `JobProfile` from `src.hr_ijp_filter.models` (Task 1).
- Produces (imported by Task 6 from `src.hr_ijp_filter.services`):
  - `extract_resume_profile(resume_markdown: str, client: OpenAI | None = None) -> ResumeProfile` — raises `ExtractionError` after one retry, `ConfigurationError` if no usable endpoint config (same contract as `extract_job_profile`).
  - `profile_is_usable(profile: ResumeProfile) -> bool` — the "properly extracted" gate: ≥1 skill OR non-empty summary.
  - **Env vars (user will provide a self-hosted extraction server IP later):** resume extraction uses `RESUME_LLM_BASE_URL` / `RESUME_LLM_API_KEY` / `RESUME_LLM_MODEL` when set, falling back to the `OPENROUTER_*` values until then. JD extraction stays on `OPENROUTER_*` unconditionally.

- [ ] **Step 1: Write the failing tests** — append to `tests/test_services.py` (reuse the file's existing fake-client pattern if one exists; otherwise this standalone fake):

```python
from types import SimpleNamespace

from src.hr_ijp_filter.models import ResumeProfile, ResumeSkill
from src.hr_ijp_filter.services import extract_resume_profile, profile_is_usable

_GOOD_PROFILE = ResumeProfile(
    skills=[ResumeSkill(name="python", aliases=["py"])],
    total_years_experience=2.0, companies=[], titles=[], education=[],
    certifications=[], summary="Engineer.", responsibilities=[], achievements=[],
)

_EMPTY_PROFILE = ResumeProfile(
    skills=[], total_years_experience=None, companies=[], titles=[],
    education=[], certifications=[], summary="", responsibilities=[], achievements=[],
)


class _FakeParse:
    def __init__(self, parsed):
        self._parsed = parsed
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        msg = SimpleNamespace(parsed=self._parsed, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _fake_client(parsed):
    fake = _FakeParse(parsed)
    return SimpleNamespace(chat=SimpleNamespace(completions=fake)), fake


def test_extract_resume_profile_returns_parsed():
    client, fake = _fake_client(_GOOD_PROFILE)
    out = extract_resume_profile("# Resume\nPython dev", client=client)
    assert out.skills[0].name == "python"
    assert fake.calls[0]["response_format"] is ResumeProfile


def test_profile_is_usable_gate():
    assert profile_is_usable(_GOOD_PROFILE) is True
    assert profile_is_usable(_EMPTY_PROFILE) is False
    summary_only = _EMPTY_PROFILE.model_copy(update={"summary": "Solid candidate."})
    assert profile_is_usable(summary_only) is True


def test_resume_extraction_uses_dedicated_model_env(monkeypatch):
    monkeypatch.setenv("RESUME_LLM_MODEL", "my-local-model")
    client, fake = _fake_client(_GOOD_PROFILE)
    extract_resume_profile("# Resume", client=client)
    assert fake.calls[0]["model"] == "my-local-model"


def test_resume_extraction_model_falls_back_to_openrouter(monkeypatch):
    monkeypatch.delenv("RESUME_LLM_MODEL", raising=False)
    monkeypatch.setenv("OPENROUTER_MODEL", "some-openrouter-model")
    client, fake = _fake_client(_GOOD_PROFILE)
    extract_resume_profile("# Resume", client=client)
    assert fake.calls[0]["model"] == "some-openrouter-model"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_services.py -v`
Expected: FAIL — `ImportError: cannot import name 'extract_resume_profile'`

- [ ] **Step 3: Implement** — in `src/hr_ijp_filter/services.py`:

Import `ResumeProfile` alongside `JobProfile`. Generalize the existing retry loop (DRY — `extract_job_profile` body becomes a one-liner over the shared helper; do NOT leave two copies of the loop):

```python
def _resume_client() -> OpenAI:
    """Client for resume extraction. TODO(handover): the client will provide a
    self-hosted OpenAI-compatible server — set RESUME_LLM_BASE_URL=http://<ip>/v1
    (+ RESUME_LLM_API_KEY if it needs one, RESUME_LLM_MODEL for the served model).
    Until then this falls back to the OpenRouter client."""
    base_url = os.environ.get("RESUME_LLM_BASE_URL")
    if not base_url:
        return _client()  # OpenRouter fallback until the extraction server exists
    return OpenAI(
        base_url=base_url,
        api_key=os.environ.get("RESUME_LLM_API_KEY") or "unused",  # self-hosted servers often need none
        timeout=60.0,
    )


def _resume_model() -> str:
    return (
        os.environ.get("RESUME_LLM_MODEL")
        or os.environ.get("OPENROUTER_MODEL")
        or "nvidia/nemotron-3-super-120b-a12b:free"
    )


def _parse_structured(system_prompt: str, user_content: str, response_format, client: OpenAI | None, model: str | None = None):
    if client is None:
        client = _client()
    # ponytail: free-tier default, slower (~19s) and can rate-limit; set OPENROUTER_MODEL to a paid model if that bites
    if model is None:
        model = os.environ.get("OPENROUTER_MODEL") or "nvidia/nemotron-3-super-120b-a12b:free"
    last_err: Exception | None = None
    for _ in range(2):  # ponytail: fixed single retry, add backoff only if flaky in practice
        try:
            resp = client.chat.completions.parse(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                response_format=response_format,
            )
        except ValueError as e:  # invalid JSON or schema validation failure from the SDK
            last_err = e
            continue
        if not resp.choices:
            last_err = ExtractionError("model returned no choices")
            continue
        message = resp.choices[0].message
        if message.parsed is not None:
            return message.parsed
        last_err = ExtractionError(message.refusal or "model returned no parsed output")
    raise ExtractionError(f"extraction failed after retry: {last_err}") from last_err


def extract_job_profile(job_description: str, client: OpenAI | None = None) -> JobProfile:
    return _parse_structured(EXTRACTION_PROMPT, job_description, JobProfile, client)


def extract_resume_profile(resume_markdown: str, client: OpenAI | None = None) -> ResumeProfile:
    if client is None:
        client = _resume_client()
    return _parse_structured(RESUME_EXTRACTION_PROMPT, resume_markdown, ResumeProfile, client, model=_resume_model())


def profile_is_usable(profile: ResumeProfile) -> bool:
    """Validation gate: 'properly extracted' = at least one skill or a real summary."""
    return bool(profile.skills) or bool(profile.summary.strip())
```

Add the resume prompt next to `EXTRACTION_PROMPT`:

```python
RESUME_EXTRACTION_PROMPT = """You extract structured candidate data from a resume (markdown or plain text). Be strictly factual — never invent skills, employers, or numbers not present in the resume.

Produce:
- skills: every technical and professional skill the candidate demonstrably has. name = canonical lowercase form ("postgresql", not "Postgres DB"). For EVERY skill, fill aliases with common abbreviations, synonyms, and resume lingo ("postgresql" -> ["postgres", "psql"], "machine learning" -> ["ml"]). Empty list only when no common variant exists.
- total_years_experience: total professional experience in years (internships count, estimate from dates; decimals fine), or null if undeterminable.
- companies: employers the candidate actually worked for (not project clients or colleges).
- titles: job titles held.
- education: one string per degree ("B.E. Computer Engineering, Thapar Institute").
- certifications: formal certifications only, empty list if none.
- summary: 2-4 sentence recruiter-style professional narrative of who this candidate is and what they are strongest at.
- responsibilities: normalized one-line statements of what the candidate did in jobs and projects.
- achievements: awards, rankings, measurable wins.

Keep skill names short (1-4 words) and lowercase."""
```

Update `EXTRACTION_PROMPT` (the JD one) — append one bullet to the "produce" list so the model fills the new `JobProfile.summary`:

```
- summary: a 2-4 sentence digest of the role: seniority, domain, and the core work. No benefits or company boilerplate.
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_services.py tests/test_routes.py -v`
Expected: PASS (JD extraction tests still green — the refactor must not change `extract_job_profile` behavior).

---

### Task 3: `to_markdown` reports OCR use

**Files:**
- Modify: `src/hr_ijp_filter/ingestion.py`
- Modify: `tests/test_ingestion.py` (update existing `to_markdown` call sites for the new return type)

**Interfaces:**
- Consumes: nothing new.
- Produces: `to_markdown(filename: str, data: bytes) -> tuple[str, bool]` — `(markdown, ocr_used)`. `ocr_used` is True iff at least one PDF page went through Tesseract; always False for DOCX. **Breaking change:** Task 6 updates `routes.py`; this task updates tests. Until Task 6 lands, `routes._ingest_one` is broken — acceptable inside one build, flagged in the ledger.

- [ ] **Step 1: Write the failing test** — append to `tests/test_ingestion.py`:

```python
import pymupdf


def _text_pdf_bytes(text: str = "Skills\nPython, SQL") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    return doc.tobytes()


def test_to_markdown_returns_ocr_flag_false_for_text_pdf():
    md, ocr_used = to_markdown("x.pdf", _text_pdf_bytes())
    assert "Python" in md
    assert ocr_used is False
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_ingestion.py -v`
Expected: the new test FAILS (`str` unpack error: "too many values to unpack" or similar). Pre-existing tests that unpack `to_markdown` as a plain string ALSO fail now — that's expected; fix them in Step 3.

- [ ] **Step 3: Implement** — in `src/hr_ijp_filter/ingestion.py`:

`_pdf_to_markdown` returns a tuple:

```python
def _pdf_to_markdown(data: bytes) -> tuple[str, bool]:
    """Per-page routing with two deterministic primitives, no layout ML:
    pages with a text layer extract via raw get_text(sort=True); textless pages
    (scanned, or text drawn as vector outlines) get full-page Tesseract.
    pymupdf4llm was removed after it dropped content on text pages and
    truncated dense OCR pages — do not reintroduce it."""
    ocr_used = False
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            parts = []
            for page in doc:
                text = page.get_text(sort=True).strip()
                if text:
                    parts.append(text)
                    continue
                try:
                    parts.append(_ocr_page(page))
                    ocr_used = True
                except RuntimeError:
                    continue  # no OCR engine locally: keep the pages we have
            return "\n\n".join(parts), ocr_used
    except Exception as e:
        raise IngestionError(f"could not parse PDF ({e.__class__.__name__})") from e
```

`to_markdown` propagates the flag:

```python
def to_markdown(filename: str, data: bytes) -> tuple[str, bool]:
    """Returns (markdown, ocr_used). ocr_used=True iff any PDF page needed Tesseract."""
    name = filename.lower()
    ocr_used = False
    if name.endswith(".pdf"):
        md, ocr_used = _pdf_to_markdown(data)
    elif name.endswith(".docx"):
        md = _docx_to_markdown(data)
    else:
        raise IngestionError("unsupported file type (need .pdf or .docx)")
    md = preprocess(md)
    if not md:
        raise IngestionError("no extractable text (scanned without OCR engine, or empty document)")
    return md, ocr_used
```

Update every existing `to_markdown(...)` call site in `tests/test_ingestion.py` to unpack: `md, _ = to_markdown(...)` (or assert the flag where the test is OCR-specific).

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_ingestion.py -v`
Expected: PASS. (`tests/test_resume_routes.py` may fail until Task 6 — check: it mocks `to_markdown` at the routes namespace; if any mock returns a bare string, update that mock to return `("md", False)` NOW so the suite stays green.)

Run: `uv run pytest --timeout=120`
Expected: all pass except any route test whose mock you just fixed — after fixing, all pass.

---

### Task 4: DB schema v2 + scoped/filtered search functions

**Files:**
- Modify: `src/hr_ijp_filter/db.py`
- Test: `tests/test_db_integration.py`

**Interfaces:**
- Consumes: nothing new (db.py stays models-free: takes/returns plain values).
- Produces (imported by Tasks 5–6 from `src.hr_ijp_filter.db`):
  - `insert_resume(filename, raw_markdown, sections, search_text, *, job_scope="all", profile: dict | None = None, requires_extraction=False, ocr_used=False) -> uuid.UUID`
  - `update_resume_extraction(resume_id: uuid.UUID, profile: dict, search_text: str) -> None` — sets profile + search_text, clears `requires_extraction`.
  - `resumes_requiring_extraction(limit: int = 50) -> list[tuple[uuid.UUID, str]]` — `(id, raw_markdown)` rows flagged for retry.
  - `bm25_search(query, limit=200, job_scope: str | None = None, min_years: float | None = None)`
  - `vector_search(qvec, model, limit=200, job_scope: str | None = None, min_years: float | None = None)`
  - `get_resume` additionally returns `job_scope`, `profile`, `requires_extraction`, `ocr_used`.

- [ ] **Step 1: Reset the dev DB** (schema is incompatible; data is disposable):

Run: `timeout 120 docker compose down -v && timeout 120 docker compose up -d db && sleep 8 && docker compose ps`
Expected: db service healthy.

- [ ] **Step 2: Write the failing tests** — append to `tests/test_db_integration.py` (follow the file's existing skipif + unique-per-run isolation pattern — dirty-DB safe, no truncates):

```python
def test_insert_resume_with_profile_and_scope():
    marker = uuid.uuid4().hex  # unique term isolates this run on a dirty DB
    rid = insert_resume(
        "scoped.pdf", "raw md", {"skills": "x"}, f"paradedbtest {marker}",
        job_scope="software",
        profile={"total_years_experience": 3.0, "skills": []},
        requires_extraction=False, ocr_used=True,
    )
    row = get_resume(rid)
    assert row["job_scope"] == "software"
    assert row["profile"]["total_years_experience"] == 3.0
    assert row["ocr_used"] is True
    assert row["requires_extraction"] is False


def test_bm25_scope_filter():
    marker = uuid.uuid4().hex
    a = insert_resume("a.pdf", "m", {}, f"scopeterm{marker}", job_scope="software")
    b = insert_resume("b.pdf", "m", {}, f"scopeterm{marker}", job_scope="marketing")
    c = insert_resume("c.pdf", "m", {}, f"scopeterm{marker}", job_scope="all")
    ids = {rid for rid, _ in bm25_search(f'"scopeterm{marker}"', job_scope="software")}
    assert a in ids and c in ids and b not in ids


def test_bm25_min_years_filter_null_passes():
    marker = uuid.uuid4().hex
    old = insert_resume("old.pdf", "m", {}, f"yearsterm{marker}",
                        profile={"total_years_experience": 10.0})
    young = insert_resume("young.pdf", "m", {}, f"yearsterm{marker}",
                          profile={"total_years_experience": 1.0})
    unknown = insert_resume("unk.pdf", "m", {}, f"yearsterm{marker}",
                            profile=None, requires_extraction=True)
    ids = {rid for rid, _ in bm25_search(f'"yearsterm{marker}"', min_years=5.0)}
    assert old in ids and unknown in ids and young not in ids


def test_retry_queue_roundtrip():
    marker = uuid.uuid4().hex
    rid = insert_resume(f"retry-{marker}.pdf", f"raw {marker}", {}, "st",
                        requires_extraction=True)
    pending = dict(resumes_requiring_extraction(limit=1000))
    assert pending.get(rid) == f"raw {marker}"
    update_resume_extraction(rid, {"skills": [{"name": "python", "aliases": []}]}, "python")
    assert get_resume(rid)["requires_extraction"] is False
    assert rid not in dict(resumes_requiring_extraction(limit=1000))
```

(Add the needed imports at the top of the file: `update_resume_extraction`, `resumes_requiring_extraction`.)

- [ ] **Step 3: Run tests to verify they fail**

Run: `DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run pytest tests/test_db_integration.py -v --timeout=120`
Expected: new tests FAIL (unknown column / unknown function / signature mismatch).

- [ ] **Step 4: Implement** — in `src/hr_ijp_filter/db.py`:

Replace the `resumes` CREATE TABLE and DELETE the `ALTER TABLE ... GENERATED ALWAYS` statement entirely (schema v2, clean volume — no migration path):

```python
_SCHEMA_STATEMENTS = [
    "CREATE EXTENSION IF NOT EXISTS pg_search",
    "CREATE EXTENSION IF NOT EXISTS vector",
    """
    CREATE TABLE IF NOT EXISTS resumes (
        id uuid PRIMARY KEY,
        filename text NOT NULL,
        uploaded_at timestamptz NOT NULL DEFAULT now(),
        raw_markdown text NOT NULL,
        sections jsonb NOT NULL,
        status text NOT NULL DEFAULT 'ok',
        job_scope text NOT NULL DEFAULT 'all',
        profile jsonb,
        requires_extraction boolean NOT NULL DEFAULT false,
        ocr_used boolean NOT NULL DEFAULT false,
        search_text text NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS resumes_bm25_idx ON resumes
    USING bm25 (id, search_text) WITH (key_field='id')
    """,
    """
    CREATE TABLE IF NOT EXISTS resume_embeddings (
        resume_id uuid NOT NULL REFERENCES resumes(id) ON DELETE CASCADE,
        section_key text NOT NULL,
        model text NOT NULL,
        dims int NOT NULL,
        embedding vector NOT NULL,
        text_snapshot text NOT NULL,
        PRIMARY KEY (resume_id, section_key, model)
    )
    """,
]
# search_text is app-written (was DB-generated): profile-derived text when the LLM
# profile exists, raw objective sections as fallback for requires_extraction rows.
# Schema v2 is incompatible with v1 volumes — `docker compose down -v` to re-init.
```

New `insert_resume`:

```python
def insert_resume(
    filename: str,
    raw_markdown: str,
    sections: dict[str, str],
    search_text: str,
    *,
    job_scope: str = "all",
    profile: dict | None = None,
    requires_extraction: bool = False,
    ocr_used: bool = False,
) -> uuid.UUID:
    rid = uuid.uuid4()
    with _connect() as conn:
        _ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO resumes
                (id, filename, raw_markdown, sections, search_text, job_scope,
                 profile, requires_extraction, ocr_used)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (rid, filename, raw_markdown, Jsonb(sections), search_text, job_scope,
             Jsonb(profile) if profile is not None else None,
             requires_extraction, ocr_used),
        )
    return rid
```

New functions:

```python
def update_resume_extraction(resume_id: uuid.UUID, profile: dict, search_text: str) -> None:
    with _connect() as conn:
        _ensure_schema(conn)
        conn.execute(
            """
            UPDATE resumes SET profile = %s, search_text = %s, requires_extraction = false
            WHERE id = %s
            """,
            (Jsonb(profile), search_text, resume_id),
        )


def resumes_requiring_extraction(limit: int = 50) -> list[tuple[uuid.UUID, str]]:
    # ponytail: limit caps one retry batch; call the endpoint again for the rest
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            "SELECT id, raw_markdown FROM resumes WHERE requires_extraction ORDER BY uploaded_at LIMIT %s",
            (limit,),
        ).fetchall()
    return [(r[0], r[1]) for r in rows]
```

Shared filter builder + updated search functions (note: `profile->>'total_years_experience'` is NULL both when profile is NULL and when the key is missing — one condition covers "unknown passes"):

```python
def _filters(job_scope: str | None, min_years: float | None, col: str = "") -> tuple[str, list]:
    sql, params = "", []
    if job_scope is not None:
        sql += f" AND {col}job_scope IN (%s, 'all')"
        params.append(job_scope)
    if min_years is not None:
        sql += (
            f" AND ({col}profile->>'total_years_experience' IS NULL"
            f" OR ({col}profile->>'total_years_experience')::float >= %s)"
        )
        params.append(min_years)
    return sql, params


def bm25_search(
    query: str, limit: int = 200,
    job_scope: str | None = None, min_years: float | None = None,
) -> list[tuple[uuid.UUID, float]]:
    fsql, fparams = _filters(job_scope, min_years)
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            f"""
            SELECT id, paradedb.score(id) AS score FROM resumes
            WHERE search_text @@@ %s{fsql}
            ORDER BY score DESC LIMIT %s
            """,
            [query, *fparams, limit],
        ).fetchall()
    return [(r[0], r[1]) for r in rows]


def vector_search(
    qvec: list[float], model: str, limit: int = 200,
    job_scope: str | None = None, min_years: float | None = None,
) -> list[tuple[uuid.UUID, float]]:
    fsql, fparams = _filters(job_scope, min_years, col="r.")
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            f"""
            SELECT e.resume_id, MIN(e.embedding <=> %s::vector) AS dist
            FROM resume_embeddings e JOIN resumes r ON r.id = e.resume_id
            WHERE e.model = %s{fsql}
            GROUP BY e.resume_id ORDER BY dist ASC LIMIT %s
            """,
            [_vec_literal(qvec), model, *fparams, limit],
        ).fetchall()
    return [(r[0], r[1]) for r in rows]
```

Extend `get_resume`'s SELECT and dict:

```python
def get_resume(resume_id: uuid.UUID) -> dict | None:
    with _connect() as conn:
        _ensure_schema(conn)
        row = conn.execute(
            """
            SELECT id, filename, uploaded_at, sections, status,
                   job_scope, profile, requires_extraction, ocr_used
            FROM resumes WHERE id = %s
            """,
            (resume_id,),
        ).fetchone()
    if row is None:
        return None
    return {
        "id": str(row[0]),
        "filename": row[1],
        "uploaded_at": row[2].isoformat(),
        "sections": row[3],
        "status": row[4],
        "job_scope": row[5],
        "profile": row[6],
        "requires_extraction": row[7],
        "ocr_used": row[8],
    }
```

Other existing callers of `insert_resume` (old positional signature, in `tests/test_db_integration.py`) must be updated to pass `search_text` as the 4th positional arg.

- [ ] **Step 5: Run tests to verify they pass**

Run: `DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run pytest tests/test_db_integration.py -v --timeout=180`
Expected: PASS.

- [ ] **Step 6: Check the actual data** (not just tests):

Run: `timeout 30 docker compose exec db psql -U ijp -d ijp -c "SELECT filename, job_scope, requires_extraction, ocr_used, left(search_text, 40), profile IS NOT NULL AS has_profile FROM resumes ORDER BY uploaded_at DESC LIMIT 5"`
Expected: rows from the tests just run, with scopes/flags/search_text visibly correct. Paste the output into the task report.

---

### Task 5: Matching — search-text builders, scope/years plumbing, summary-first query

**Files:**
- Modify: `src/hr_ijp_filter/matching.py`
- Test: `tests/test_matching.py`

**Interfaces:**
- Consumes: `bm25_search`/`vector_search` new params (Task 4), `ResumeProfile` (Task 1), `OBJECTIVE_KEYS` from `src.hr_ijp_filter.sections`.
- Produces (imported by Task 6 from `src.hr_ijp_filter.matching`):
  - `profile_search_text(profile: ResumeProfile) -> str` — skill names + aliases + titles + companies + education + certifications, space-joined.
  - `raw_search_text(sections: dict[str, str]) -> str` — objective sections concatenated (the old generated-column logic, now app-side).
  - `match(profile: JobProfile, top_k: int = 20, query_text: str | None = None, job_scope: str | None = None) -> list[MatchResult]` — vector query text preference: `profile.summary` → `query_text` → joined keywords; passes `job_scope` and `profile.min_years_experience` to both legs.

- [ ] **Step 1: Write the failing tests** — append to `tests/test_matching.py`:

```python
from src.hr_ijp_filter.matching import match, profile_search_text, raw_search_text
from src.hr_ijp_filter.models import JobProfile, Keyword, ResumeProfile, ResumeSkill


def _resume_profile():
    return ResumeProfile(
        skills=[ResumeSkill(name="postgresql", aliases=["postgres", "psql"])],
        total_years_experience=2.0,
        companies=["Credlix"], titles=["Software Engineer Intern"],
        education=["B.E. Computer Engineering"], certifications=["AWS SAA"],
        summary="ignored here", responsibilities=["r"], achievements=["a"],
    )


def test_profile_search_text_has_aliases_and_objective_fields():
    text = profile_search_text(_resume_profile())
    for expected in ("postgresql", "postgres", "psql", "Credlix",
                     "Software Engineer Intern", "B.E. Computer Engineering", "AWS SAA"):
        assert expected in text
    assert "ignored here" not in text  # summary is vector-side, not BM25-side


def test_raw_search_text_concatenates_objective_sections():
    text = raw_search_text({"skills": "python", "education": "B.E.", "summary": "nope"})
    assert "python" in text and "B.E." in text and "nope" not in text


def test_match_passes_scope_years_and_prefers_summary(monkeypatch):
    seen = {}

    def fake_bm25(query, limit=200, job_scope=None, min_years=None):
        seen["bm25"] = (job_scope, min_years)
        return []

    def fake_vec(qvec, model, limit=200, job_scope=None, min_years=None):
        seen["vec"] = (job_scope, min_years)
        return []

    def fake_embed(texts):
        seen["query_text"] = texts[0]
        return [[0.0] * 3]

    monkeypatch.setattr("src.hr_ijp_filter.matching.bm25_search", fake_bm25)
    monkeypatch.setattr("src.hr_ijp_filter.matching.vector_search", fake_vec)
    monkeypatch.setattr("src.hr_ijp_filter.matching.embed", fake_embed)

    profile = JobProfile(
        must_have=[Keyword(keyword="python", aliases=[])], nice_to_have=[],
        min_years_experience=3, education=[], certifications=[],
        summary="Senior backend role.",
    )
    match(profile, query_text="raw posting text", job_scope="software")
    assert seen["bm25"] == ("software", 3)
    assert seen["vec"] == ("software", 3)
    assert seen["query_text"] == "Senior backend role."  # summary wins over raw text


def test_match_falls_back_to_query_text_without_summary(monkeypatch):
    seen = {}
    monkeypatch.setattr("src.hr_ijp_filter.matching.bm25_search", lambda *a, **k: [])
    monkeypatch.setattr("src.hr_ijp_filter.matching.vector_search", lambda *a, **k: [])

    def fake_embed(texts):
        seen["query_text"] = texts[0]
        return [[0.0] * 3]

    monkeypatch.setattr("src.hr_ijp_filter.matching.embed", fake_embed)
    profile = JobProfile(
        must_have=[], nice_to_have=[], min_years_experience=None,
        education=[], certifications=[],
    )
    match(profile, query_text="raw posting text")
    assert seen["query_text"] == "raw posting text"
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_matching.py -v`
Expected: FAIL — `ImportError: cannot import name 'profile_search_text'`.

- [ ] **Step 3: Implement** — in `src/hr_ijp_filter/matching.py`:

Add imports: `ResumeProfile` from models, `OBJECTIVE_KEYS` from `src.hr_ijp_filter.sections`.

```python
def profile_search_text(profile: ResumeProfile) -> str:
    """BM25 document text from the extracted objective profile (summary stays vector-side)."""
    parts: list[str] = []
    for s in profile.skills:
        parts.append(s.name)
        parts.extend(s.aliases)
    parts += profile.titles + profile.companies + profile.education + profile.certifications
    return " ".join(parts)


def raw_search_text(sections: dict[str, str]) -> str:
    """Fallback BM25 text for requires_extraction rows — the old generated-column logic."""
    return " ".join(sections.get(k, "") for k in OBJECTIVE_KEYS)
```

Update `match` (only the leg calls and query-text line change):

```python
def match(
    profile: JobProfile,
    top_k: int = 20,
    query_text: str | None = None,
    job_scope: str | None = None,
) -> list[MatchResult]:
    min_years = profile.min_years_experience
    bm25 = bm25_search(
        build_bm25_query(profile), limit=POOL_LIMIT,
        job_scope=job_scope, min_years=min_years,
    )
    text = profile.summary.strip() or query_text or " ".join(_all_terms(profile))
    qvec = embed([text])[0]
    vec = vector_search(
        qvec, MODEL_NAME, limit=POOL_LIMIT,
        job_scope=job_scope, min_years=min_years,
    )
    # ... rest unchanged ...
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_matching.py -v`
Expected: PASS (new + all pre-existing fusion/query tests).

---

### Task 6: Routes — job_scope form field, inline extraction, retry endpoint, /match scope

**Files:**
- Modify: `src/hr_ijp_filter/routes.py`
- Delete: `scripts/backfill_embeddings.py` (dropped by user — retry endpoint + re-upload replace it; remove the now-empty `scripts/` dir)
- Test: `tests/test_resume_routes.py`, `tests/test_match_route.py`

**Interfaces:**
- Consumes: everything produced by Tasks 1–5 (exact signatures in those tasks' Interfaces blocks).
- Produces: HTTP surface —
  - `POST /resumes` gains form field `job_scope: str = Form("all")`; 422 when not in `JOB_SCOPES`. Per-file results now carry `extracted` + `ocr_used`.
  - `POST /resumes/retry-extraction` → `RetryExtractionResponse`.
  - `POST /match` accepts `job_scope`; 422 when not in `JOB_SCOPES`.

- [ ] **Step 1: Write the failing tests**

Append to `tests/test_resume_routes.py` (follow the file's existing mock style — it patches at the `src.hr_ijp_filter.routes` namespace):

```python
from src.hr_ijp_filter.models import ResumeProfile, ResumeSkill
from src.hr_ijp_filter.services import ExtractionError

_PROFILE = ResumeProfile(
    skills=[ResumeSkill(name="python", aliases=["py"])],
    total_years_experience=2.0, companies=[], titles=[], education=[],
    certifications=[], summary="Engineer.", responsibilities=["did x"], achievements=[],
)

_PDF_FILES = {"files": ("a.pdf", b"%PDF fake", "application/pdf")}


def _patch_happy_path(monkeypatch, inserted):
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.to_markdown", lambda name, data: ("# md", True)
    )
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.extract_resume_profile", lambda md: _PROFILE
    )
    monkeypatch.setattr("src.hr_ijp_filter.routes.embed", lambda texts: [[0.0] * 3 for _ in texts])
    monkeypatch.setattr("src.hr_ijp_filter.routes.insert_embeddings", lambda rid, rows: None)

    def fake_insert(filename, md, sections, search_text, **kw):
        inserted.update(kw, filename=filename, search_text=search_text)
        return uuid.uuid4()

    monkeypatch.setattr("src.hr_ijp_filter.routes.insert_resume", fake_insert)


def test_upload_with_scope_stores_profile(monkeypatch):
    inserted = {}
    _patch_happy_path(monkeypatch, inserted)
    r = client.post("/resumes", files=[("files", _PDF_FILES["files"])], data={"job_scope": "software"})
    assert r.status_code == 200
    result = r.json()["results"][0]
    assert result["status"] == "ok"
    assert result["extracted"] is True and result["ocr_used"] is True
    assert inserted["job_scope"] == "software"
    assert inserted["requires_extraction"] is False
    assert "python" in inserted["search_text"] and "py" in inserted["search_text"]


def test_upload_unknown_scope_422():
    r = client.post("/resumes", files=[("files", _PDF_FILES["files"])], data={"job_scope": "astrology"})
    assert r.status_code == 422


def test_upload_extraction_failure_stores_degraded(monkeypatch):
    inserted = {}
    _patch_happy_path(monkeypatch, inserted)

    def boom(md):
        raise ExtractionError("nope")

    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_resume_profile", boom)
    r = client.post("/resumes", files=[("files", _PDF_FILES["files"])])
    result = r.json()["results"][0]
    assert result["status"] == "ok"          # file is NOT failed
    assert result["extracted"] is False
    assert inserted["requires_extraction"] is True
    assert inserted["profile"] is None


def test_retry_extraction_endpoint(monkeypatch):
    rid = uuid.uuid4()
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.resumes_requiring_extraction", lambda: [(rid, "# raw md")]
    )
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.extract_resume_profile", lambda md: _PROFILE
    )
    updated = {}
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.update_resume_extraction",
        lambda r, p, s: updated.update(rid=r, profile=p, search_text=s),
    )
    monkeypatch.setattr("src.hr_ijp_filter.routes.embed", lambda texts: [[0.0] * 3 for _ in texts])
    monkeypatch.setattr("src.hr_ijp_filter.routes.insert_embeddings", lambda rid, rows: None)
    r = client.post("/resumes/retry-extraction")
    assert r.status_code == 200
    assert r.json() == {"attempted": 1, "succeeded": 1}
    assert updated["rid"] == rid
```

Append to `tests/test_match_route.py`:

```python
def test_match_unknown_scope_422():
    r = client.post("/match", json={"job_description": "x", "job_scope": "astrology"})
    assert r.status_code == 422


def test_match_passes_scope(monkeypatch):
    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_job_profile", lambda text: PROFILE)
    seen = {}

    def fake_match(profile, top_k, query_text, job_scope):
        seen["job_scope"] = job_scope
        return [RESULT]

    monkeypatch.setattr("src.hr_ijp_filter.routes.run_match", fake_match)
    r = client.post("/match", json={"job_description": "x", "job_scope": "software"})
    assert r.status_code == 200
    assert seen["job_scope"] == "software"
```

Also update the two pre-existing `test_match_route.py` fakes (`lambda profile, top_k, query_text: ...`) to accept the new kwarg: `lambda profile, top_k, query_text, job_scope: ...`.

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_resume_routes.py tests/test_match_route.py -v`
Expected: new tests FAIL (`insert_resume` signature mismatch, no retry route, 200 instead of 422, etc.).

- [ ] **Step 3: Implement** — rewrite the relevant parts of `src/hr_ijp_filter/routes.py`:

New/changed imports:

```python
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile

from src.hr_ijp_filter.db import (
    get_resume,
    insert_embeddings,
    insert_resume,
    resumes_requiring_extraction,
    update_resume_extraction,
)
from src.hr_ijp_filter.matching import match as run_match
from src.hr_ijp_filter.matching import profile_search_text, raw_search_text
from src.hr_ijp_filter.models import (
    JOB_SCOPES,
    JobProfile,
    MatchRequest,
    MatchResponse,
    ResumeProfile,
    ResumeUploadResponse,
    ResumeUploadResult,
    RetryExtractionResponse,
    jobDescription,
)
from src.hr_ijp_filter.sections import split_sections
from src.hr_ijp_filter.services import (
    ConfigurationError,
    ExtractionError,
    extract_job_profile,
    extract_resume_profile,
    profile_is_usable,
)
```

(`FUZZY_KEYS`, `DIMS`, `MODEL_NAME`, `embed` imports: keep `embed`/`DIMS`/`MODEL_NAME`; drop `FUZZY_KEYS` — the raw-section embedder goes away.)

Replace `_embed_fuzzy_sections` with:

```python
def _embed_profile(resume_id, profile: ResumeProfile) -> None:
    texts = {
        "summary": profile.summary.strip(),
        "responsibilities": "\n".join(profile.responsibilities),
        "achievements": "\n".join(profile.achievements),
    }
    texts = {k: v for k, v in texts.items() if v}
    if not texts:
        return
    try:
        keys = list(texts)
        vectors = embed([texts[k] for k in keys])
        insert_embeddings(
            resume_id,
            [(k, MODEL_NAME, DIMS, v, texts[k]) for k, v in zip(keys, vectors)],
        )
    except Exception:
        # ponytail: embedding failure must not fail ingestion — resume stays BM25-searchable
        logger.exception("embedding failed for resume %s", resume_id)
```

Replace `_ingest_one`:

```python
def _ingest_one(filename: str, data: bytes, job_scope: str) -> ResumeUploadResult:
    try:
        md, ocr_used = to_markdown(filename, data)
        sections = split_sections(md)
        profile: ResumeProfile | None = None
        try:
            candidate = extract_resume_profile(md)
            if profile_is_usable(candidate):
                profile = candidate
            else:
                logger.warning("extraction gate rejected junk profile for %s", filename)
        except (ExtractionError, OpenAIError):
            # ConfigurationError deliberately NOT caught: no API key = 500, not silent degradation
            logger.exception("resume extraction failed for %s; storing degraded", filename)
        search_text = profile_search_text(profile) if profile else raw_search_text(sections)
        rid = insert_resume(
            filename, md, sections, search_text,
            job_scope=job_scope,
            profile=profile.model_dump() if profile else None,
            requires_extraction=profile is None,
            ocr_used=ocr_used,
        )
        if profile:
            _embed_profile(rid, profile)
        return ResumeUploadResult(
            filename=filename, status="ok", resume_id=str(rid),
            sections=sorted(sections), extracted=profile is not None, ocr_used=ocr_used,
        )
    except IngestionError as e:
        logger.warning("ingestion failed for %s: %s", filename, e)
        return ResumeUploadResult(filename=filename, status="failed", reason=str(e))
    except psycopg.Error:
        logger.exception("storing resume %s failed", filename)
        return ResumeUploadResult(filename=filename, status="failed", reason="storage error")
```

Update `upload_resumes` — add the form field and validation, pass scope through:

```python
@router.post("/resumes")
async def upload_resumes(
    files: list[UploadFile] = File(...),
    job_scope: str = Form("all"),  # TODO(handover): buckets live in models.JOB_SCOPES
) -> ResumeUploadResponse:
    if job_scope not in JOB_SCOPES:
        raise HTTPException(
            status_code=422, detail=f"unknown job_scope; use one of {sorted(JOB_SCOPES)}"
        )
    if not 1 <= len(files) <= MAX_FILES:
        raise HTTPException(status_code=422, detail=f"upload between 1 and {MAX_FILES} files")
    payloads: list[tuple[str, bytes]] = []
    for f in files:
        data = await f.read()
        if len(data) > MAX_FILE_BYTES:
            raise HTTPException(status_code=422, detail="each file must be 5 MB or less")
        payloads.append((f.filename or "unnamed", data))
    try:
        results = [
            await run_in_threadpool(_ingest_one, name, data, job_scope)
            for name, data in payloads
        ]
    except ConfigurationError:
        logger.exception("resume ingestion misconfigured")
        raise HTTPException(status_code=500, detail="server misconfigured")
    except OperationalError:
        logger.exception("database unreachable during resume ingestion")
        raise HTTPException(status_code=503, detail="database unavailable")
    return ResumeUploadResponse(results=results)
```

Add the retry endpoint:

```python
@router.post("/resumes/retry-extraction")
def retry_extraction() -> RetryExtractionResponse:
    """Re-run LLM extraction for resumes stored degraded (requires_extraction)."""
    try:
        rows = resumes_requiring_extraction()
        succeeded = 0
        for rid, raw_md in rows:
            try:
                candidate = extract_resume_profile(raw_md)
                if not profile_is_usable(candidate):
                    continue
                update_resume_extraction(rid, candidate.model_dump(), profile_search_text(candidate))
                _embed_profile(rid, candidate)
                succeeded += 1
            except (ExtractionError, OpenAIError):
                logger.exception("retry extraction failed for %s", rid)
        return RetryExtractionResponse(attempted=len(rows), succeeded=succeeded)
    except ConfigurationError:
        logger.exception("retry extraction misconfigured")
        raise HTTPException(status_code=500, detail="server misconfigured")
    except OperationalError:
        logger.exception("database unreachable during retry extraction")
        raise HTTPException(status_code=503, detail="database unavailable")
```

Update `match_resumes` — scope validation + pass-through (add right after the exactly-one check):

```python
    if req.job_scope is not None and req.job_scope not in JOB_SCOPES:
        raise HTTPException(
            status_code=422, detail=f"unknown job_scope; use one of {sorted(JOB_SCOPES)}"
        )
```

and change the call to:

```python
        results = run_match(
            profile, top_k=req.top_k, query_text=req.job_description, job_scope=req.job_scope
        )
```

Delete the backfill script:

Run: `rm scripts/backfill_embeddings.py && rm -rf scripts/__pycache__ && rmdir scripts`

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_resume_routes.py tests/test_match_route.py tests/test_routes.py -v`
Expected: PASS.

- [ ] **Step 5: Full suite**

Run: `uv run pytest --timeout=120`
Expected: all unit tests pass; only DB/embed skips remain.

---

### Task 7: REFERENCE.md — new surface + the two user-requested flags

**Files:**
- Modify: `REFERENCE.md`

**Interfaces:** none (docs only). A reviewer should be able to operate every endpoint from this file alone.

- [ ] **Step 1: Update REFERENCE.md.** Concretely:

1. **`POST /resumes`** section: document the `job_scope` form field (default `"all"`, allowed values = `models.JOB_SCOPES`, 422 otherwise), the inline LLM extraction step, and the new per-file response fields `extracted` / `ocr_used`. State the degraded path: extraction failure still stores the file (`extracted: false`) flagged `requires_extraction`.
2. New **`POST /resumes/retry-extraction`** section: no body; re-runs extraction on flagged rows (batch of 50 per call); response `{"attempted": n, "succeeded": m}`; 500 misconfigured / 503 db.
3. New **`POST /match`** section (carried over from the hybrid-matching build — it was never documented): body `{job_description}` XOR `{job_profile}`, optional `top_k` (1–100, default 20) and `job_scope`; response `results` list of `{resume_id, filename, fused_score, bm25_rank, vector_rank, matched_keywords}`; hybrid BM25+vector RRF explanation in one sentence; JD `min_years_experience` acts as a hard filter (resumes with unknown years pass); errors 422/500/502/503 per existing conventions.
4. **Data-model paragraph** ("three artifacts"): raw markdown (source of truth), `profile` jsonb (objective, feeds `search_text` for BM25), LLM summary fields (embedded per section into `resume_embeddings`). `search_text` is app-written; raw objective sections only for `requires_extraction` rows.
5. **⚠ Known trade-off callout (user-requested, make it visually loud):**

```markdown
> ⚠️ **Deliberate trade-off — synchronous extraction.** `POST /resumes` calls the LLM
> once per file inside the request: a 20-file batch on the free-tier model can take
> minutes. Fine for an internal tool. **To change later:** move the
> `extract_resume_profile` call in `routes._ingest_one` to a background worker and
> let `requires_extraction` + `POST /resumes/retry-extraction` drive the queue.
>
> 🔧 **TODO(handover):** job-scope buckets are hardcoded in `models.JOB_SCOPES` —
> the client will define the real list; edit that one set.
```

6. `to_markdown` row in the functions table: return type is now `(markdown, ocr_used)`.
6b. **Env vars**: document `RESUME_LLM_BASE_URL` / `RESUME_LLM_API_KEY` / `RESUME_LLM_MODEL` — resume extraction hits this OpenAI-compatible server when set (the client's self-hosted box, IP to be provided), falls back to `OPENROUTER_*` until then. JD extraction always uses `OPENROUTER_*`.
7. Models table: add `ResumeProfile`/`ResumeSkill`/`RetryExtractionResponse`, update `ResumeUploadResult`/`MatchRequest`/`JobProfile` rows.
8. Project structure tree: remove `scripts/` if listed (it never was — verify), no other structural change.

- [ ] **Step 2: Verify docs match code**

Run: `uv run python -c "from src.hr_ijp_filter.models import JOB_SCOPES; print(sorted(JOB_SCOPES))"` and cross-check every endpoint/field named in the edited sections against `routes.py`/`models.py`. Expected: no drift.

---

### Task 8: Live E2E with real data (also closes out hybrid-matching Task 4's E2E)

**Files:** none created — verification only. Requires `.env` with `OPENROUTER_API_KEY` (never print it) and the real PDFs in `/home/shaurya/documents/`.

**Interfaces:** consumes the full stack.

- [ ] **Step 1: Clean rebuild** (schema v2 → volume must go):

Run: `timeout 600 docker compose down -v && timeout 600 docker compose up -d --build`
Expected: both services up; `timeout 60 curl -s localhost:8000/docs -o /dev/null -w "%{http_code}"` → 200.

- [ ] **Step 2: Ingest real resumes with a scope** (free model is slow — generous timeout):

Run: `timeout 420 curl -s -X POST localhost:8000/resumes -F "job_scope=software" $(for f in /home/shaurya/documents/*.pdf; do printf ' -F files=@%q' "$f"; done) | python3 -m json.tool`
Expected: every file `"status": "ok"`; note each file's `extracted` and `ocr_used` (the vector-outline resume should show `ocr_used: true`).

- [ ] **Step 3: Inspect the actual stored data** (the real gate — not the JSON response):

Run: `timeout 30 docker compose exec db psql -U ijp -d ijp -c "SELECT filename, job_scope, requires_extraction, ocr_used, jsonb_array_length(profile->'skills') AS n_skills, left(profile->>'summary', 60) AS summary, left(search_text, 60) AS search_text FROM resumes ORDER BY uploaded_at"`

and: `timeout 30 docker compose exec db psql -U ijp -d ijp -c "SELECT r.filename, e.section_key, e.dims, left(e.text_snapshot, 50) FROM resume_embeddings e JOIN resumes r ON r.id = e.resume_id ORDER BY r.filename, e.section_key"`

Expected: every extracted resume has plausible skills count (>3 for these resumes), a real recruiter-style summary, search_text visibly built from skills/aliases (lowercase canonical names), and 1–3 embedding rows (`summary`/`responsibilities`/`achievements`). **Read the summaries — do they describe the actual candidates?** Paste both outputs into the report.

- [ ] **Step 4: Real match, scoped** — a software JD through the full path (LLM JD extraction → BM25 with boosted multi-term query through real `@@@` → vector leg → RRF):

Run:
```bash
timeout 180 curl -s -X POST localhost:8000/match -H 'Content-Type: application/json' -d '{
  "job_description": "We need a backend engineering intern with Python, FastAPI and PostgreSQL experience. RAG or LLM application experience is a plus. NoSQL like MongoDB nice to have.",
  "job_scope": "software",
  "top_k": 10
}' | python3 -m json.tool
```
Expected: results non-empty; the strongest backend/Python resume ranks first; `bm25_rank` AND `vector_rank` both non-null for top hits; `matched_keywords` plausible (contains python/fastapi/postgresql variants actually on that resume, no substring junk).

- [ ] **Step 5: Scope filter proves itself**

Run the same match body with `"job_scope": "marketing"`.
Expected: `results: []` (every stored resume is scope `software` — nothing may leak across scopes).

- [ ] **Step 6: Retry endpoint smoke**

Run: `timeout 60 curl -s -X POST localhost:8000/resumes/retry-extraction | python3 -m json.tool`
Expected: `{"attempted": 0, "succeeded": 0}` (nothing flagged on a healthy run).

- [ ] **Step 7: Full test suite, then shut down** (user rule: always compose down after):

Run: `DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run --env-file .env pytest --timeout=300`
Expected: all pass (DB integration included; embed tests still opt-in).

Run: `timeout 120 docker compose down`
Expected: stack stopped. Report the final counts + all pasted DB snapshots.
