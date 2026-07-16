# Job Posting Keyword Extraction Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Replace the frequency-based keyword extractor with a single LLM call (OpenRouter, `openai` SDK) that returns a structured, resume-matchable `JobProfile` from a job posting.

**Architecture:** `POST /jobDescription` → `services.extract_job_profile()` → one `chat.completions.parse()` call to OpenRouter with `JobProfile` as the response format → Pydantic-validated profile back to the client. One retry on validation failure, then HTTP 502.

**Tech Stack:** Python 3.14, FastAPI, Pydantic, `openai` SDK (pointed at OpenRouter), pytest.

## Global Constraints

- **NO GIT OPERATIONS. Do not run `git add`, `git commit`, or any other git command anywhere in this session. The user has explicitly forbidden it. There are no commit steps in this plan on purpose — do not add them.**
- Python `>=3.14` (already pinned in `.python-version` / `pyproject.toml`).
- Only new runtime dependency allowed: `openai`. Only new dev dependency: `pytest`.
- All env vars: `OPENROUTER_API_KEY` (required), `OPENROUTER_MODEL` (default `openai/gpt-4o-mini`), `OPENROUTER_BASE_URL` (default `https://openrouter.ai/api/v1`).
- Do not edit `main.py` (project convention, see `REFERENCE.md`).
- Run all commands from the repo root `/home/shaurya/Projects/HR-IJP-Filter` with `uv run`.

---

### Task 1: Dependencies + `JobProfile` models

**Files:**
- Modify: `pyproject.toml` (via `uv add`, not by hand)
- Modify: `src/hr_ijp_filter/models.py`
- Test: `tests/test_models.py` (create; also create empty `tests/` dir implicitly)

**Interfaces:**
- Consumes: nothing.
- Produces: `Keyword(keyword: str, aliases: list[str])` and `JobProfile(must_have: list[Keyword], nice_to_have: list[Keyword], min_years_experience: int | None, education: list[str], certifications: list[str])` in `src/hr_ijp_filter/models.py`. All fields are **required** (no defaults) — the OpenAI SDK's strict structured-output mode rejects schemas with optional properties. Tasks 2 and 3 import both.

- [ ] **Step 1: Add dependencies**

Run:
```bash
uv add openai
uv add --dev pytest
```
Expected: both resolve and appear in `pyproject.toml` (`openai` under `dependencies`, `pytest` under the dev group). Do NOT commit anything.

- [ ] **Step 2: Write the failing test**

Create `tests/test_models.py`:

```python
from src.hr_ijp_filter.models import JobProfile, Keyword


def test_job_profile_parses_llm_shaped_json():
    raw = """{
        "must_have": [
            {"keyword": "machine learning", "aliases": ["ML", "deep learning"]},
            {"keyword": "python", "aliases": []}
        ],
        "nice_to_have": [{"keyword": "kubernetes", "aliases": ["k8s"]}],
        "min_years_experience": 5,
        "education": ["B.Tech"],
        "certifications": []
    }"""
    profile = JobProfile.model_validate_json(raw)
    assert profile.must_have[0] == Keyword(keyword="machine learning", aliases=["ML", "deep learning"])
    assert profile.nice_to_have[0].aliases == ["k8s"]
    assert profile.min_years_experience == 5


def test_min_years_experience_accepts_null():
    raw = '{"must_have": [], "nice_to_have": [], "min_years_experience": null, "education": [], "certifications": []}'
    assert JobProfile.model_validate_json(raw).min_years_experience is None
```

- [ ] **Step 3: Run test to verify it fails**

Run: `uv run pytest tests/test_models.py -v`
Expected: FAIL with `ImportError: cannot import name 'JobProfile'`

- [ ] **Step 4: Write the models**

In `src/hr_ijp_filter/models.py`, add below the existing `jobDescription` class (leave `jobDescription` untouched):

```python
class Keyword(BaseModel):
    keyword: str
    aliases: list[str]


class JobProfile(BaseModel):
    must_have: list[Keyword]
    nice_to_have: list[Keyword]
    min_years_experience: int | None
    education: list[str]
    certifications: list[str]
```

- [ ] **Step 5: Run test to verify it passes**

Run: `uv run pytest tests/test_models.py -v`
Expected: 2 passed

---

### Task 2: `extract_job_profile` service

**Files:**
- Modify: `src/hr_ijp_filter/services.py` (full rewrite — delete `STOP_WORDS` and `extract_key_words`)
- Test: `tests/test_services.py` (create)

**Interfaces:**
- Consumes: `JobProfile` from `src/hr_ijp_filter/models.py` (Task 1).
- Produces: `extract_job_profile(job_description: str, client: OpenAI | None = None) -> JobProfile` and `class ExtractionError(Exception)` in `src/hr_ijp_filter/services.py`. Task 3 imports both. The `client` parameter exists so tests inject a fake; production callers pass nothing.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_services.py`:

```python
from unittest.mock import MagicMock

import pytest

from src.hr_ijp_filter.models import JobProfile, Keyword
from src.hr_ijp_filter.services import ExtractionError, extract_job_profile

PROFILE = JobProfile(
    must_have=[Keyword(keyword="python", aliases=[])],
    nice_to_have=[Keyword(keyword="kubernetes", aliases=["k8s"])],
    min_years_experience=3,
    education=["B.Tech"],
    certifications=[],
)


def make_response(parsed, refusal=None):
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(parsed=parsed, refusal=refusal))]
    return resp


def test_returns_parsed_profile():
    client = MagicMock()
    client.chat.completions.parse.return_value = make_response(PROFILE)
    result = extract_job_profile("need a python dev", client=client)
    assert result == PROFILE
    assert client.chat.completions.parse.call_count == 1


def test_retries_once_then_succeeds():
    client = MagicMock()
    client.chat.completions.parse.side_effect = [
        ValueError("invalid json"),
        make_response(PROFILE),
    ]
    result = extract_job_profile("need a python dev", client=client)
    assert result == PROFILE
    assert client.chat.completions.parse.call_count == 2


def test_raises_extraction_error_after_retry_exhausted():
    client = MagicMock()
    client.chat.completions.parse.side_effect = ValueError("invalid json")
    with pytest.raises(ExtractionError):
        extract_job_profile("need a python dev", client=client)
    assert client.chat.completions.parse.call_count == 2


def test_refusal_counts_as_failure():
    client = MagicMock()
    client.chat.completions.parse.return_value = make_response(None, refusal="I cannot do that")
    with pytest.raises(ExtractionError, match="I cannot do that"):
        extract_job_profile("need a python dev", client=client)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_services.py -v`
Expected: FAIL with `ImportError: cannot import name 'ExtractionError'`

- [ ] **Step 3: Rewrite services.py**

Replace the **entire contents** of `src/hr_ijp_filter/services.py` with:

```python
import os

from openai import OpenAI

from src.hr_ijp_filter.models import JobProfile

EXTRACTION_PROMPT = """You extract structured hiring requirements from job postings (technical and non-technical).

From the job posting, produce:
- must_have: keywords the posting requires (skills, tools, competencies).
- nice_to_have: keywords the posting prefers or lists as a bonus.
- For EVERY keyword, fill aliases with common abbreviations, synonyms, and resume lingo a candidate might write instead (e.g. "kubernetes" -> ["k8s"], "machine learning" -> ["ML"], "human resources operations" -> ["people ops", "HR ops"]). Use an empty list only when no common variant exists.
- min_years_experience: minimum years of overall experience required, or null if not stated.
- education: required degrees or qualifications, empty list if none.
- certifications: required or preferred certifications, empty list if none.

Extract only what the posting asks of candidates. Ignore company boilerplate, benefits, and EEO statements. Keep keywords short (1-4 words) and lowercase."""


class ExtractionError(Exception):
    pass


def _client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ExtractionError("OPENROUTER_API_KEY is not set")
    return OpenAI(
        base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=api_key,
    )


def extract_job_profile(job_description: str, client: OpenAI | None = None) -> JobProfile:
    if client is None:
        client = _client()
    model = os.environ.get("OPENROUTER_MODEL", "openai/gpt-4o-mini")
    last_err: Exception | None = None
    for _ in range(2):  # ponytail: fixed single retry, add backoff only if flaky in practice
        try:
            resp = client.chat.completions.parse(
                model=model,
                messages=[
                    {"role": "system", "content": EXTRACTION_PROMPT},
                    {"role": "user", "content": job_description},
                ],
                response_format=JobProfile,
            )
        except ValueError as e:  # invalid JSON or schema validation failure from the SDK
            last_err = e
            continue
        message = resp.choices[0].message
        if message.parsed is not None:
            return message.parsed
        last_err = ExtractionError(message.refusal or "model returned no parsed output")
    raise ExtractionError(f"extraction failed after retry: {last_err}") from last_err
```

Notes for the implementer:
- `client.chat.completions.parse` is the `openai` SDK's structured-output method: it converts the `JobProfile` Pydantic model into a strict JSON schema, sends it as `response_format`, and returns the validated instance on `message.parsed`. Pydantic's `ValidationError` subclasses `ValueError`, which is why the retry catches `ValueError` — it deliberately does NOT catch `openai.APIError` (network/5xx), because the SDK already retries those internally (default `max_retries=2`).
- The old `STOP_WORDS` set and `extract_key_words` function are deleted per the spec — no rule-based fallback.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_services.py -v`
Expected: 4 passed

---

### Task 3: Route update + live check + docs

**Files:**
- Modify: `src/hr_ijp_filter/routes.py`
- Modify: `REFERENCE.md` (the `POST /jobDescription`, services, models, and dependencies sections)
- Test: `tests/test_routes.py` (create), `tests/test_live.py` (create)

**Interfaces:**
- Consumes: `extract_job_profile`, `ExtractionError` from `src/hr_ijp_filter/services.py` (Task 2); `JobProfile`, `Keyword`, `jobDescription` from `src/hr_ijp_filter/models.py` (Task 1).
- Produces: `POST /jobDescription` returning `JobProfile` JSON (200) or `{"detail": "..."}` (502).

- [ ] **Step 1: Write the failing route tests**

Create `tests/test_routes.py`:

```python
from fastapi.testclient import TestClient

from main import app
from src.hr_ijp_filter.models import JobProfile, Keyword
from src.hr_ijp_filter.services import ExtractionError

client = TestClient(app)

PROFILE = JobProfile(
    must_have=[Keyword(keyword="python", aliases=[])],
    nice_to_have=[],
    min_years_experience=None,
    education=[],
    certifications=[],
)


def test_job_description_returns_profile(monkeypatch):
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.extract_job_profile", lambda text: PROFILE
    )
    r = client.post("/jobDescription", json={"job_description": "need a python dev"})
    assert r.status_code == 200
    assert r.json()["must_have"] == [{"keyword": "python", "aliases": []}]


def test_job_description_returns_502_on_extraction_failure(monkeypatch):
    def boom(text):
        raise ExtractionError("extraction failed after retry: invalid json")

    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_job_profile", boom)
    r = client.post("/jobDescription", json={"job_description": "need a python dev"})
    assert r.status_code == 502
    assert "extraction failed" in r.json()["detail"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_routes.py -v`
Expected: FAIL — the 200 test gets a `list` body (old keyword list behavior) or a `TypeError`, and the 502 test gets an unhandled `ExtractionError` instead of a 502 response.

- [ ] **Step 3: Update the route**

Replace the **entire contents** of `src/hr_ijp_filter/routes.py` with:

```python
from fastapi import APIRouter, HTTPException
from openai import OpenAIError

from src.hr_ijp_filter.models import JobProfile, jobDescription
from src.hr_ijp_filter.services import ExtractionError, extract_job_profile

router = APIRouter()


@router.get("/")
def read_root():
    return {"Hello": "World"}


@router.get("/items/{item_id}")
def read_item(item_id: int, q: str | None = None):
    return {"item_id": item_id, "q": q}


@router.post("/jobDescription")
def upload_job_description(data: jobDescription) -> JobProfile:
    try:
        return extract_job_profile(data.job_description)
    except (ExtractionError, OpenAIError) as e:
        raise HTTPException(status_code=502, detail=str(e))
```

Note: the handler is `def`, not `async def` — the OpenAI call is blocking, and a sync handler makes FastAPI run it in its threadpool instead of blocking the event loop.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_routes.py -v`
Expected: 2 passed

- [ ] **Step 5: Add the live check**

Create `tests/test_live.py`:

```python
"""Live check against OpenRouter. Runs only when OPENROUTER_API_KEY is set:

    OPENROUTER_API_KEY=sk-or-... uv run pytest tests/test_live.py -v -s
"""

import os

import pytest

from src.hr_ijp_filter.services import extract_job_profile

SAMPLE_POSTING = """
Senior HR Business Partner — Bengaluru

We are looking for an experienced HR Business Partner to join our People team.

Requirements:
- 5+ years of experience in human resources, with at least 2 years as an HRBP
- Strong knowledge of performance management and employee relations
- Hands-on experience with HRIS platforms (Workday preferred)
- Excellent stakeholder management and communication skills
- MBA in HR or equivalent qualification required

Nice to have:
- SHRM-CP or SHRM-SCP certification
- Experience with compensation benchmarking
"""


@pytest.mark.skipif(
    not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY"
)
def test_live_extraction():
    profile = extract_job_profile(SAMPLE_POSTING)
    print(profile.model_dump_json(indent=2))
    assert profile.must_have, "expected at least one must-have keyword"
    assert profile.min_years_experience == 5
```

Run without a key: `uv run pytest tests/test_live.py -v` — Expected: 1 skipped.
If the user has exported `OPENROUTER_API_KEY`, run it once with `-s` and eyeball the printed profile.

- [ ] **Step 6: Run the full suite**

Run: `uv run pytest -v`
Expected: 8 passed, 1 skipped (live test, unless a key is set)

- [ ] **Step 7: Update REFERENCE.md**

In `REFERENCE.md`, make these edits:

1. In the models table, replace the single-row table with:

```markdown
| Model            | Fields               | Type  |
| ---------------- | -------------------- | ----- |
| `jobDescription` | `job_description`    | `str` |
| `Keyword`        | `keyword`, `aliases` | `str`, `list[str]` |
| `JobProfile`     | `must_have`, `nice_to_have`, `min_years_experience`, `education`, `certifications` | `list[Keyword]`, `list[Keyword]`, `int \| None`, `list[str]`, `list[str]` |
```

2. In the services table, replace the `extract_key_words` row with:

```markdown
| Function              | Input                          | Output          | Description                        |
| --------------------- | ------------------------------ | --------------- | ---------------------------------- |
| `extract_job_profile` | `str` (posting text), optional `OpenAI` client | `JobProfile` | One LLM call via OpenRouter; structured keywords with aliases, experience, education, certifications. Raises `ExtractionError` after one retry. |
```

3. In the `POST /jobDescription` section, replace the response line and purpose with:

```markdown
- **Request body:** `{"job_description": "..."}`
- **Response:** `JobProfile` JSON (`must_have`/`nice_to_have` keywords with aliases, `min_years_experience`, `education`, `certifications`); `502` if the LLM call fails after one retry.
- **Env vars:** `OPENROUTER_API_KEY` (required), `OPENROUTER_MODEL` (default `openai/gpt-4o-mini`), `OPENROUTER_BASE_URL` (default `https://openrouter.ai/api/v1`).
- **Purpose:** Extracts a structured, resume-matchable profile from a job posting.
```

4. In the dependencies table, add:

```markdown
| openai  | latest    | LLM calls via OpenRouter |
```
