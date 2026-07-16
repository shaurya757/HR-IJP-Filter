# Hybrid Resume Matching Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rank stored resumes against a job posting: true BM25 (ParadeDB `pg_search`) over objective sections + pgvector cosine over embedded fuzzy sections, fused with Reciprocal Rank Fusion, served by `POST /match`.

**Architecture:** ParadeDB replaces the plain pgvector image (one Postgres with both `pg_search` and `vector` extensions). `embeddings.py` wraps a swappable local model (BGE-small first). At ingestion, fuzzy sections get embedded and stored. `matching.py` runs both retrieval legs in parallel over the pool and RRF-fuses ranks; the route returns top-K with per-leg evidence.

**Tech Stack:** Python 3.14, FastAPI, psycopg 3, ParadeDB (pg_search + pgvector), sentence-transformers (BAAI/bge-small-en-v1.5, 384 dims), pytest.

## Global Constraints

- **NO GIT OPERATIONS. Do not run `git add`, `git commit`, `git status`, or any other git command anywhere in this session. The user has explicitly forbidden it. There are no commit steps in this plan on purpose — do not add them.**
- Only new Python dependency allowed: `sentence-transformers` (runtime). ParadeDB is a compose image swap, not a dependency. No `pgvector` Python package — vectors pass as string literals.
- Do not edit `main.py`. Do not touch `services.py`, `ingestion.py`, `sections.py`, or existing tests except where a task explicitly says to modify a file.
- BM25 and vector legs run in PARALLEL over the pool and are rank-fused (RRF, k=60) — never funnel one into the other.
- Embedding rows carry `model` + `dims`; only fuzzy sections `summary`, `responsibilities`, `achievements` get embedded (NOT `header`).
- Errors follow existing conventions: generic client messages, `logger.exception` server-side; 502 extraction, 500 `ConfigurationError`, 503 DB unavailable.
- Run from repo root with `uv run`. DB-backed tests are `skipif`-gated on `DATABASE_URL`; embedding-model tests are gated on `RUN_EMBED_TESTS=1` (first run downloads ~130 MB).
- Heads-up on runtimes: `uv add sentence-transformers` pulls torch (~2 GB). Docker build in Task 4 gets slower — expected, not a failure.

---

### Task 1: ParadeDB swap + schema + search/vector DB functions

**Files:**
- Modify: `docker-compose.yml` (db image only)
- Modify: `src/hr_ijp_filter/db.py`
- Test: `tests/test_db_integration.py` (append)

**Interfaces:**
- Consumes: existing `db.py` (`_connect`, `_ensure_schema`, `insert_resume`, `get_resume`), existing `resumes` table.
- Produces (Task 3 imports these):
  - `insert_embeddings(resume_id: uuid.UUID, rows: list[tuple[str, str, int, list[float], str]]) -> None` — rows are `(section_key, model, dims, vector, text_snapshot)`.
  - `bm25_search(query: str, limit: int = 200) -> list[tuple[uuid.UUID, float]]` — (id, score), best first. Empty list if query matches nothing.
  - `vector_search(qvec: list[float], model: str, limit: int = 200) -> list[tuple[uuid.UUID, float]]` — (resume_id, cosine distance), best (smallest) first, best-section per resume.
  - `get_search_texts(ids: list[uuid.UUID]) -> dict[uuid.UUID, str]`.

- [ ] **Step 1: Swap the db image**

In `docker-compose.yml`, change the db service image line:

```yaml
    image: paradedb/paradedb:latest-pg17
```

Everything else (env, ports, volume, healthcheck) stays identical. Note for the implementer: the existing `pgdata` volume was initialized by `pgvector/pgvector:pg17`; ParadeDB pg17 reads the same data format. If the db container fails to start on the old volume, run `docker compose down -v` (dev data is disposable) and `docker compose up -d db` fresh.

- [ ] **Step 2: Write the failing integration tests**

Append to `tests/test_db_integration.py`:

```python
def test_bm25_search_ranks_keyword_match_first():
    from src.hr_ijp_filter.db import bm25_search, insert_resume

    kube_id = insert_resume(
        "kube.pdf", "raw", {"skills": "kubernetes docker terraform", "experience": "platform team"}
    )
    hr_id = insert_resume(
        "hr.pdf", "raw", {"skills": "workday employee relations", "experience": "hrbp"}
    )
    results = bm25_search('"kubernetes" OR "terraform"', limit=10)
    ids = [r[0] for r in results]
    assert kube_id in ids
    assert hr_id not in ids


def test_embeddings_roundtrip_and_vector_search():
    from src.hr_ijp_filter.db import insert_embeddings, insert_resume, vector_search

    a = insert_resume("a.pdf", "raw", {"summary": "text"})
    b = insert_resume("b.pdf", "raw", {"summary": "text"})
    insert_embeddings(a, [("summary", "test-model", 3, [1.0, 0.0, 0.0], "text a")])
    insert_embeddings(b, [("summary", "test-model", 3, [0.0, 1.0, 0.0], "text b")])
    results = vector_search([1.0, 0.0, 0.0], "test-model", limit=5)
    assert results[0][0] == a          # exact direction match ranks first
    assert results[0][1] < results[1][1]  # smaller cosine distance first


def test_get_search_texts():
    from src.hr_ijp_filter.db import get_search_texts, insert_resume

    rid = insert_resume("c.pdf", "raw", {"skills": "python sql"})
    texts = get_search_texts([rid])
    assert "python sql" in texts[rid]
```

- [ ] **Step 3: Run tests to verify behavior**

Run: `uv run pytest tests/test_db_integration.py -v` (no DATABASE_URL)
Expected: all skipped (gate works). Then bring the DB up and see them FAIL for the right reason:

```bash
docker compose up -d db
DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run pytest tests/test_db_integration.py -v
```
Expected: the 2 old tests pass, the 3 new ones FAIL with `ImportError` (functions don't exist yet).

- [ ] **Step 4: Extend db.py**

In `src/hr_ijp_filter/db.py`, replace the `_SCHEMA` constant and `_ensure_schema`, and add the new functions (keep everything else):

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
        status text NOT NULL DEFAULT 'ok'
    )
    """,
    """
    ALTER TABLE resumes ADD COLUMN IF NOT EXISTS search_text text
    GENERATED ALWAYS AS (
        coalesce(sections->>'skills', '') || ' ' ||
        coalesce(sections->>'experience', '') || ' ' ||
        coalesce(sections->>'education', '') || ' ' ||
        coalesce(sections->>'certifications', '')
    ) STORED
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
# ponytail: no HNSW index — exact cosine scan is milliseconds at tens-of-thousands
# scale, and an untyped vector column stays model/dims-agnostic. Add a typed
# column + HNSW when the pool outgrows exact scan.


def _ensure_schema(conn: psycopg.Connection) -> None:
    global _schema_ready
    if not _schema_ready:
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)
        _schema_ready = True


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(str(x) for x in vec) + "]"


def insert_embeddings(
    resume_id: uuid.UUID, rows: list[tuple[str, str, int, list[float], str]]
) -> None:
    with _connect() as conn:
        _ensure_schema(conn)
        for section_key, model, dims, vec, snapshot in rows:
            conn.execute(
                """
                INSERT INTO resume_embeddings
                    (resume_id, section_key, model, dims, embedding, text_snapshot)
                VALUES (%s, %s, %s, %s, %s::vector, %s)
                ON CONFLICT (resume_id, section_key, model)
                DO UPDATE SET embedding = EXCLUDED.embedding,
                              dims = EXCLUDED.dims,
                              text_snapshot = EXCLUDED.text_snapshot
                """,
                (resume_id, section_key, model, dims, _vec_literal(vec), snapshot),
            )


def bm25_search(query: str, limit: int = 200) -> list[tuple[uuid.UUID, float]]:
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            """
            SELECT id, paradedb.score(id) AS score FROM resumes
            WHERE search_text @@@ %s
            ORDER BY score DESC LIMIT %s
            """,
            (query, limit),
        ).fetchall()
    return [(r[0], r[1]) for r in rows]


def vector_search(
    qvec: list[float], model: str, limit: int = 200
) -> list[tuple[uuid.UUID, float]]:
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            """
            SELECT resume_id, MIN(embedding <=> %s::vector) AS dist
            FROM resume_embeddings WHERE model = %s
            GROUP BY resume_id ORDER BY dist ASC LIMIT %s
            """,
            (_vec_literal(qvec), model, limit),
        ).fetchall()
    return [(r[0], r[1]) for r in rows]


def get_search_texts(ids: list[uuid.UUID]) -> dict[uuid.UUID, str]:
    if not ids:
        return {}
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            "SELECT id, search_text FROM resumes WHERE id = ANY(%s)", (ids,)
        ).fetchall()
    return {r[0]: r[1] or "" for r in rows}
```

- [ ] **Step 5: Verify against live ParadeDB**

```bash
docker compose down && docker compose up -d db && sleep 6
DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run pytest tests/test_db_integration.py -v
```
Expected: 5 passed. If the old volume trips extension/startup errors: `docker compose down -v`, retry once, and note it in the report.

- [ ] **Step 6: Full unit suite unaffected**

Run: `uv run pytest --ignore=tests/test_live.py -q`
Expected: all pass (db tests skip without DATABASE_URL).

---

### Task 2: `embeddings.py` — swappable local embedder

**Files:**
- Modify: `pyproject.toml` (via `uv add` only)
- Create: `src/hr_ijp_filter/embeddings.py`
- Test: `tests/test_embeddings.py`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces (Tasks 3–4 import these): `embed(texts: list[str]) -> list[list[float]]`, `MODEL_NAME: str = "BAAI/bge-small-en-v1.5"`, `DIMS: int = 384` in `src/hr_ijp_filter/embeddings.py`. Raises `ConfigurationError` if the model cannot load.

- [ ] **Step 1: Add dependency**

Run: `uv add sentence-transformers`
Expected: resolves (pulls torch, large — takes a few minutes). Do NOT commit.

- [ ] **Step 2: Write the gated failing test**

Create `tests/test_embeddings.py`:

```python
"""Real-model test. Gated: downloads ~130 MB on first run.

    RUN_EMBED_TESTS=1 uv run pytest tests/test_embeddings.py -v
"""

import os

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("RUN_EMBED_TESTS"), reason="set RUN_EMBED_TESTS=1"
)


def test_embed_returns_dims_vectors_deterministically():
    from src.hr_ijp_filter.embeddings import DIMS, embed

    v1, v2 = embed(["led hr transformation projects", "kubernetes platform work"])
    assert len(v1) == DIMS and len(v2) == DIMS
    assert v1 != v2
    assert embed(["led hr transformation projects"])[0] == pytest.approx(v1)


def test_similar_texts_are_closer_than_dissimilar():
    from src.hr_ijp_filter.embeddings import embed

    def cos(a, b):
        num = sum(x * y for x, y in zip(a, b))
        den = (sum(x * x for x in a) ** 0.5) * (sum(y * y for y in b) ** 0.5)
        return num / den

    hr1, hr2, tech = embed(
        ["managed employee relations and payroll",
         "handled HR operations and people processes",
         "optimized GPU kernels in CUDA"]
    )
    assert cos(hr1, hr2) > cos(hr1, tech)
```

- [ ] **Step 3: Run to verify fail**

Run: `RUN_EMBED_TESTS=1 uv run pytest tests/test_embeddings.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.hr_ijp_filter.embeddings'`. (Without the env var: 2 skipped.)

- [ ] **Step 4: Implement**

Create `src/hr_ijp_filter/embeddings.py`:

```python
from src.hr_ijp_filter.services import ConfigurationError

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DIMS = 384

_model = None  # loaded once per process, same singleton pattern as markitdown/Tesseract


def _get_model():
    global _model
    if _model is None:
        try:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(MODEL_NAME)
        except Exception as e:
            raise ConfigurationError(f"embedding model failed to load: {e.__class__.__name__}") from e
    return _model


def embed(texts: list[str]) -> list[list[float]]:
    """Swap point: to change models, edit MODEL_NAME/DIMS and this body only."""
    vectors = _get_model().encode(texts, normalize_embeddings=True)
    return [v.tolist() for v in vectors]
```

- [ ] **Step 5: Run to verify pass**

Run: `RUN_EMBED_TESTS=1 uv run pytest tests/test_embeddings.py -v`
Expected: 2 passed (first run downloads the model). Then `uv run pytest --ignore=tests/test_live.py -q` — everything else unaffected.

---

### Task 3: `matching.py` — query building, RRF, match()

**Files:**
- Create: `src/hr_ijp_filter/matching.py`
- Modify: `src/hr_ijp_filter/models.py` (append)
- Test: `tests/test_matching.py`

**Interfaces:**
- Consumes: `bm25_search`, `vector_search`, `get_search_texts` (Task 1); `embed`, `MODEL_NAME` (Task 2); `JobProfile`, `Keyword` from `models.py`.
- Produces (Task 4 imports these): `match(profile: JobProfile, top_k: int = 20, query_text: str | None = None) -> list[MatchResult]`, `build_bm25_query(profile: JobProfile) -> str`, `rrf(rankings: list[list], k: int = 60) -> dict` in `src/hr_ijp_filter/matching.py`; `MatchResult`, `MatchRequest`, `MatchResponse` in `models.py`.

- [ ] **Step 1: Add the response/request models**

Append to `src/hr_ijp_filter/models.py`:

```python
class MatchResult(BaseModel):
    resume_id: str
    filename: str
    fused_score: float
    bm25_rank: int | None      # 1-based; None = not in this leg's top-200
    vector_rank: int | None
    matched_keywords: list[str]


class MatchRequest(BaseModel):
    job_description: str | None = None
    job_profile: JobProfile | None = None
    top_k: int = Field(20, ge=1, le=100)


class MatchResponse(BaseModel):
    results: list[MatchResult]
```

- [ ] **Step 2: Write the failing tests**

Create `tests/test_matching.py`:

```python
import uuid
from unittest.mock import patch

from src.hr_ijp_filter.matching import build_bm25_query, match, rrf
from src.hr_ijp_filter.models import JobProfile, Keyword

PROFILE = JobProfile(
    must_have=[Keyword(keyword="kubernetes", aliases=["k8s"])],
    nice_to_have=[Keyword(keyword="terraform", aliases=[])],
    min_years_experience=None,
    education=[],
    certifications=[],
)


def test_build_bm25_query_boosts_must_have_and_includes_aliases():
    q = build_bm25_query(PROFILE)
    assert '"kubernetes"^2' in q
    assert '"k8s"' in q
    assert '"terraform"' in q and '"terraform"^2' not in q
    assert " OR " in q


def test_rrf_rewards_presence_in_both_rankings():
    a, b, c = uuid.uuid4(), uuid.uuid4(), uuid.uuid4()
    scores = rrf([[a, b], [a, c]])
    assert scores[a] > scores[b] and scores[a] > scores[c]
    assert scores[a] == (1 / 61) * 2


def test_match_fuses_legs_and_reports_evidence():
    a, b = uuid.uuid4(), uuid.uuid4()
    with (
        patch("src.hr_ijp_filter.matching.bm25_search", return_value=[(a, 9.0), (b, 4.0)]),
        patch("src.hr_ijp_filter.matching.vector_search", return_value=[(b, 0.1)]),
        patch("src.hr_ijp_filter.matching.embed", return_value=[[0.0] * 3]),
        patch(
            "src.hr_ijp_filter.matching.get_search_texts",
            return_value={a: "kubernetes and k8s admin", b: "terraform modules"},
        ),
        patch(
            "src.hr_ijp_filter.matching.get_filenames",
            return_value={a: "a.pdf", b: "b.pdf"},
        ),
    ):
        results = match(PROFILE, top_k=5)
    by_id = {r.resume_id: r for r in results}
    assert by_id[str(b)].bm25_rank == 2 and by_id[str(b)].vector_rank == 1
    assert by_id[str(a)].bm25_rank == 1 and by_id[str(a)].vector_rank is None
    assert by_id[str(b)].fused_score > by_id[str(a)].fused_score  # in both legs
    assert "kubernetes" in by_id[str(a)].matched_keywords
    assert "terraform" in by_id[str(b)].matched_keywords


def test_match_query_text_used_for_vector_leg():
    with (
        patch("src.hr_ijp_filter.matching.bm25_search", return_value=[]),
        patch("src.hr_ijp_filter.matching.vector_search", return_value=[]) as vs,
        patch("src.hr_ijp_filter.matching.embed", return_value=[[0.5] * 3]) as em,
        patch("src.hr_ijp_filter.matching.get_search_texts", return_value={}),
        patch("src.hr_ijp_filter.matching.get_filenames", return_value={}),
    ):
        match(PROFILE, query_text="we need a platform engineer")
        em.assert_called_once_with(["we need a platform engineer"])
        match(PROFILE)  # no raw text: falls back to keywords+aliases text
        assert "kubernetes" in em.call_args[0][0][0]
```

Note: the tests reference `get_filenames` — this task adds it to `db.py` (tiny helper, declared here rather than Task 1 so the diff stays reviewable in one place).

- [ ] **Step 3: Run to verify fail**

Run: `uv run pytest tests/test_matching.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.hr_ijp_filter.matching'`

- [ ] **Step 4: Add `get_filenames` to db.py**

Append to `src/hr_ijp_filter/db.py`:

```python
def get_filenames(ids: list[uuid.UUID]) -> dict[uuid.UUID, str]:
    if not ids:
        return {}
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            "SELECT id, filename FROM resumes WHERE id = ANY(%s)", (ids,)
        ).fetchall()
    return {r[0]: r[1] for r in rows}
```

- [ ] **Step 5: Implement matching.py**

Create `src/hr_ijp_filter/matching.py`:

```python
from collections import defaultdict

from src.hr_ijp_filter.db import bm25_search, get_filenames, get_search_texts, vector_search
from src.hr_ijp_filter.embeddings import MODEL_NAME, embed
from src.hr_ijp_filter.models import JobProfile, MatchResult

RRF_K = 60
POOL_LIMIT = 200


def build_bm25_query(profile: JobProfile) -> str:
    terms: list[str] = []
    for kw in profile.must_have:
        terms.append(f'"{kw.keyword}"^2')
        terms.extend(f'"{a}"' for a in kw.aliases)
    for kw in profile.nice_to_have:
        terms.append(f'"{kw.keyword}"')
        terms.extend(f'"{a}"' for a in kw.aliases)
    return " OR ".join(terms)


def rrf(rankings: list[list], k: int = RRF_K) -> dict:
    scores: dict = defaultdict(float)
    for ranking in rankings:
        for i, item in enumerate(ranking):
            scores[item] += 1.0 / (k + i + 1)
    return dict(scores)


def _all_terms(profile: JobProfile) -> list[str]:
    terms = []
    for kw in profile.must_have + profile.nice_to_have:
        terms.append(kw.keyword)
        terms.extend(kw.aliases)
    return terms


def match(
    profile: JobProfile, top_k: int = 20, query_text: str | None = None
) -> list[MatchResult]:
    bm25 = bm25_search(build_bm25_query(profile), limit=POOL_LIMIT)
    text = query_text or " ".join(_all_terms(profile))
    qvec = embed([text])[0]
    vec = vector_search(qvec, MODEL_NAME, limit=POOL_LIMIT)

    bm25_ids = [rid for rid, _ in bm25]
    vec_ids = [rid for rid, _ in vec]
    fused = rrf([bm25_ids, vec_ids])
    top = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
    top_ids = [rid for rid, _ in top]

    bm25_rank = {rid: i + 1 for i, rid in enumerate(bm25_ids)}
    vec_rank = {rid: i + 1 for i, rid in enumerate(vec_ids)}
    texts = get_search_texts(top_ids)
    names = get_filenames(top_ids)
    terms = _all_terms(profile)

    results = []
    for rid, score in top:
        haystack = texts.get(rid, "").lower()
        results.append(
            MatchResult(
                resume_id=str(rid),
                filename=names.get(rid, ""),
                fused_score=round(score, 6),
                bm25_rank=bm25_rank.get(rid),
                vector_rank=vec_rank.get(rid),
                matched_keywords=[t for t in terms if t.lower() in haystack],
            )
        )
    return results
```

- [ ] **Step 6: Run to verify pass**

Run: `uv run pytest tests/test_matching.py -v`
Expected: 4 passed. Then full suite: `uv run pytest --ignore=tests/test_live.py -q` — all pass.

---

### Task 4: `/match` route + ingestion embedding hook + backfill + Docker + docs

**Files:**
- Modify: `src/hr_ijp_filter/routes.py` (append route; extend `_ingest_one`)
- Create: `scripts/backfill_embeddings.py`
- Modify: `Dockerfile` (bake embedding model)
- Modify: `REFERENCE.md`
- Test: `tests/test_match_route.py`

**Interfaces:**
- Consumes: `match` (Task 3), `MatchRequest`/`MatchResponse` (Task 3), `embed`/`MODEL_NAME`/`DIMS` (Task 2), `insert_embeddings` (Task 1), existing `extract_job_profile`, `FUZZY_KEYS` from `sections.py`.
- Produces: `POST /match`; embeddings written at ingestion; `uv run python scripts/backfill_embeddings.py`.

- [ ] **Step 1: Write the failing route tests**

Create `tests/test_match_route.py`:

```python
import uuid

from fastapi.testclient import TestClient

from main import app
from src.hr_ijp_filter.models import JobProfile, Keyword, MatchResult

client = TestClient(app)

PROFILE = JobProfile(
    must_have=[Keyword(keyword="kubernetes", aliases=["k8s"])],
    nice_to_have=[],
    min_years_experience=None,
    education=[],
    certifications=[],
)
RESULT = MatchResult(
    resume_id=str(uuid.UUID(int=7)), filename="a.pdf", fused_score=0.03,
    bm25_rank=1, vector_rank=2, matched_keywords=["kubernetes"],
)


def test_match_with_profile(monkeypatch):
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.run_match", lambda profile, top_k, query_text: [RESULT]
    )
    r = client.post("/match", json={"job_profile": PROFILE.model_dump(), "top_k": 5})
    assert r.status_code == 200
    assert r.json()["results"][0]["matched_keywords"] == ["kubernetes"]


def test_match_with_raw_description_extracts_first(monkeypatch):
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.extract_job_profile", lambda text: PROFILE
    )
    seen = {}

    def fake_match(profile, top_k, query_text):
        seen["query_text"] = query_text
        return [RESULT]

    monkeypatch.setattr("src.hr_ijp_filter.routes.run_match", fake_match)
    r = client.post("/match", json={"job_description": "need a k8s platform engineer"})
    assert r.status_code == 200
    assert seen["query_text"] == "need a k8s platform engineer"


def test_match_requires_exactly_one_input():
    assert client.post("/match", json={}).status_code == 422
    assert (
        client.post(
            "/match",
            json={"job_description": "x", "job_profile": PROFILE.model_dump()},
        ).status_code
        == 422
    )
```

- [ ] **Step 2: Run to verify fail**

Run: `uv run pytest tests/test_match_route.py -v`
Expected: FAIL (404s / AttributeError — route and `run_match` import don't exist).

- [ ] **Step 3: Add the route and the ingestion hook**

In `src/hr_ijp_filter/routes.py`, extend imports:

```python
from src.hr_ijp_filter.db import get_resume, insert_embeddings, insert_resume
from src.hr_ijp_filter.embeddings import DIMS, MODEL_NAME, embed
from src.hr_ijp_filter.matching import match as run_match
from src.hr_ijp_filter.models import (
    JobProfile,
    MatchRequest,
    MatchResponse,
    ResumeUploadResponse,
    ResumeUploadResult,
    jobDescription,
)
from src.hr_ijp_filter.sections import FUZZY_KEYS
```

In `_ingest_one`, after the `insert_resume` call and before returning the ok result, add:

```python
        _embed_fuzzy_sections(rid, sections)
```

and add the helper + route:

```python
def _embed_fuzzy_sections(resume_id, sections: dict[str, str]) -> None:
    keys = [k for k in FUZZY_KEYS if k != "header" and sections.get(k)]
    if not keys:
        return
    try:
        vectors = embed([sections[k] for k in keys])
        insert_embeddings(
            resume_id,
            [(k, MODEL_NAME, DIMS, v, sections[k]) for k, v in zip(keys, vectors)],
        )
    except Exception:
        # ponytail: embedding failure must not fail ingestion — resume stays BM25-searchable
        logger.exception("embedding failed for resume %s", resume_id)


@router.post("/match")
def match_resumes(req: MatchRequest) -> MatchResponse:
    if bool(req.job_description) == bool(req.job_profile):
        raise HTTPException(
            status_code=422, detail="provide exactly one of job_description or job_profile"
        )
    try:
        profile = req.job_profile or extract_job_profile(req.job_description)
        results = run_match(profile, top_k=req.top_k, query_text=req.job_description)
        return MatchResponse(results=results)
    except ConfigurationError:
        logger.exception("match misconfigured")
        raise HTTPException(status_code=500, detail="server misconfigured")
    except (ExtractionError, OpenAIError):
        logger.exception("profile extraction failed during match")
        raise HTTPException(status_code=502, detail="keyword extraction failed")
    except OperationalError:
        logger.exception("database unreachable during match")
        raise HTTPException(status_code=503, detail="database unavailable")
```

(`extract_job_profile`, `ConfigurationError`, `ExtractionError`, `OpenAIError`, `OperationalError`, `logger` are already imported in `routes.py`.)

- [ ] **Step 4: Run to verify pass**

Run: `uv run pytest tests/test_match_route.py tests/test_resume_routes.py -v`
Expected: all pass (resume-route tests confirm the ingestion hook didn't break batch semantics — `_embed_fuzzy_sections` swallows its own failures, and with mocked `insert_resume` the hook logs and continues).

- [ ] **Step 5: Backfill script**

Create `scripts/backfill_embeddings.py`:

```python
"""Embed fuzzy sections of resumes ingested before the matching build.

    DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run python scripts/backfill_embeddings.py
"""

import uuid

from src.hr_ijp_filter.db import _connect, _ensure_schema, insert_embeddings
from src.hr_ijp_filter.embeddings import DIMS, MODEL_NAME, embed
from src.hr_ijp_filter.sections import FUZZY_KEYS

with _connect() as conn:
    _ensure_schema(conn)
    rows = conn.execute(
        """
        SELECT r.id, r.sections FROM resumes r
        WHERE NOT EXISTS (
            SELECT 1 FROM resume_embeddings e
            WHERE e.resume_id = r.id AND e.model = %s
        )
        """,
        (MODEL_NAME,),
    ).fetchall()

done = 0
for rid, sections in rows:
    keys = [k for k in FUZZY_KEYS if k != "header" and sections.get(k)]
    if not keys:
        continue
    vectors = embed([sections[k] for k in keys])
    insert_embeddings(
        uuid.UUID(str(rid)),
        [(k, MODEL_NAME, DIMS, v, sections[k]) for k, v in zip(keys, vectors)],
    )
    done += 1
print(f"backfilled {done} of {len(rows)} resumes")
```

- [ ] **Step 6: Bake the model into the Docker image**

In `Dockerfile`, after the `RUN uv sync --frozen --no-dev` line, add:

```dockerfile
RUN uv run --no-sync python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('BAAI/bge-small-en-v1.5')"
```

(Downloads the model into the image layer so containers don't fetch it at runtime. Build gets slower and the image larger — torch is the bulk. Accepted; a CPU-only torch index is the future optimization if image size matters.)

- [ ] **Step 7: End-to-end verification (docker available)**

```bash
docker compose up -d --build
sleep 8
DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run python scripts/backfill_embeddings.py
curl -s -X POST http://localhost:8000/match -H "Content-Type: application/json" \
  -d '{"job_description": "Looking for a backend engineer with Python, FastAPI, PostgreSQL and RAG experience"}' | head -c 1200
```
Expected: 200 with ranked results including `bm25_rank`/`vector_rank`/`matched_keywords` evidence; previously ingested resumes appear. **Then inspect the actual stored/returned data, not just status codes** (project rule): confirm `matched_keywords` are plausible for the top hit and embeddings exist (`SELECT count(*) FROM resume_embeddings`).

- [ ] **Step 8: Update REFERENCE.md**

1. Project structure tree: add `embeddings.py  # swappable local embedder (BGE-small)`, `matching.py  # BM25 + vector + RRF`, `scripts/backfill_embeddings.py`.
2. Models table — add:

```markdown
| `MatchRequest` | `job_description`, `job_profile`, `top_k` | `str \| None`, `JobProfile \| None`, `int (1-100, default 20)` |
| `MatchResult` | `resume_id`, `filename`, `fused_score`, `bm25_rank`, `vector_rank`, `matched_keywords` | `str`, `str`, `float`, `int \| None`, `int \| None`, `list[str]` |
| `MatchResponse` | `results` | `list[MatchResult]` |
```

3. New module table rows: `embed` (texts → 384-dim vectors, BGE-small singleton, raises `ConfigurationError`), `match` (JobProfile → ranked `MatchResult`s; parallel BM25 + vector legs, RRF k=60), `build_bm25_query`, `insert_embeddings`/`bm25_search`/`vector_search` in the db section.
4. Routes section — add:

```markdown
### `POST /match`
- **Request body:** exactly one of `job_description` (raw text, runs LLM extraction first) or `job_profile` (pre-extracted); optional `top_k` (default 20).
- **Response:** `{"results": [{resume_id, filename, fused_score, bm25_rank, vector_rank, matched_keywords}]}` — parallel BM25 (pg_search, must-have keywords boosted, aliases included) + pgvector cosine over fuzzy-section embeddings, RRF-fused. `422` bad input; `502` extraction failed; `500` misconfigured; `503` database unavailable.
- **Purpose:** Rank the stored resume pool against a job posting with per-leg evidence.
```

5. Dependencies table: add `sentence-transformers | latest | local embeddings (BAAI/bge-small-en-v1.5)`. Note the db image is now `paradedb/paradedb:latest-pg17` (pg_search BM25 + pgvector in one Postgres).
6. Running section: add the backfill one-liner from Step 5's docstring.

- [ ] **Step 9: Final full suite**

Run: `uv run pytest --ignore=tests/test_live.py -q`
Expected: all pass; db-gated and embed-gated tests skip without their env vars.
