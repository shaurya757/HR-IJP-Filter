# Resume Ingestion Pipeline Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Ingest resumes as PDF/DOCX (single or bulk via API), convert to markdown (with automatic OCR for scanned pages), split rule-based into canonical sections, store in Postgres.

**Architecture:** `routes.py` (HTTP: limits, batch isolation) → `ingestion.py` (bytes → clean markdown; all engine logic lives here) → `sections.py` (markdown → canonical dict, pure function) → `db.py` (psycopg persistence). No LLM anywhere in this pipeline. Docker Compose runs the app (with Tesseract baked in) plus a pgvector-ready Postgres.

**Tech Stack:** Python 3.14, FastAPI, pymupdf4llm (PyMuPDF), markitdown, psycopg 3, pytest, Docker Compose.

## Global Constraints

- **NO GIT OPERATIONS. Do not run `git add`, `git commit`, `git status`, or any other git command anywhere in this session. The user has explicitly forbidden it. There are no commit steps in this plan on purpose — do not add them.**
- Only new dependencies allowed: `pymupdf4llm`, `markitdown[docx]`, `psycopg[binary]` (runtime). No new dev dependencies.
- Do not edit `main.py` (project convention) and do not touch the existing job-posting code (`services.py`, existing routes/tests) except where a task explicitly says to modify `routes.py` or `models.py`.
- **OCR strategy (decided):** Tesseract is invoked by pymupdf4llm in-process, per page that needs OCR, statelessly — there is NO engine instance to launch, pool, or keep warm per call. The only module-level singleton is markitdown's converter object. Do not add any OCR instance management.
- Env var: `DATABASE_URL` (required for DB paths; missing → `ConfigurationError` → HTTP 500 "server misconfigured", reusing the existing exception from `services.py`).
- Run everything from repo root `/home/shaurya/Projects/HR-IJP-Filter` with `uv run` (pytest pythonpath already configured).
- Upload limits (from spec): 1–20 files per request, `.pdf`/`.docx` only, ≤5 MB per file; zero files, >20 files, or an oversize file → HTTP 422 for the request.

---

### Task 1: Dependencies + section splitter (`sections.py`)

**Files:**
- Modify: `pyproject.toml` (via `uv add` only, never by hand)
- Create: `src/hr_ijp_filter/sections.py`
- Test: `tests/test_sections.py`

**Interfaces:**
- Consumes: nothing.
- Produces: `split_sections(md: str) -> dict[str, str]`, plus constants `OBJECTIVE_KEYS: tuple[str, ...]` and `FUZZY_KEYS: tuple[str, ...]` in `src/hr_ijp_filter/sections.py`. Tasks 4 and 5 import `split_sections`.

- [ ] **Step 1: Add dependencies**

Run:
```bash
uv add pymupdf4llm "markitdown[docx]" "psycopg[binary]"
```
Expected: resolves and adds all three to `[project] dependencies` in `pyproject.toml`. Do NOT commit.

- [ ] **Step 2: Write the failing tests**

Create `tests/test_sections.py`:

```python
from src.hr_ijp_filter.sections import FUZZY_KEYS, OBJECTIVE_KEYS, split_sections


def test_markdown_headings_split_into_canonical_keys():
    md = (
        "# Jane Doe\njane@corp.com | Bengaluru\n\n"
        "## Professional Summary\nHR leader with a decade of experience.\n\n"
        "## Work Experience\nHRBP at Acme Corp (2018-2024).\n\n"
        "## Education\nMBA in HR, 2016.\n\n"
        "## Technical Skills\nWorkday, Excel."
    )
    s = split_sections(md)
    assert "jane@corp.com" in s["header"]
    assert "decade of experience" in s["summary"]
    assert "Acme Corp" in s["experience"]
    assert "MBA" in s["education"]
    assert "Workday" in s["skills"]


def test_bold_and_plain_headings_match_synonyms():
    md = (
        "**Objective:**\nGrow into a people-ops leadership role.\n\n"
        "CERTIFICATIONS\nSHRM-CP, 2022.\n\n"
        "Accomplishments\nEmployee of the year."
    )
    s = split_sections(md)
    assert "people-ops" in s["summary"]
    assert "SHRM-CP" in s["certifications"]
    assert "Employee of the year" in s["achievements"]


def test_unknown_headings_fold_into_current_section():
    md = "## Work Experience\nAcme Corp.\n\n## Volunteering\nTaught weekend classes."
    s = split_sections(md)
    assert "Volunteering" not in s  # not a canonical key
    assert "Taught weekend classes" in s["experience"]


def test_repeated_headings_concatenate():
    md = "## Skills\nPython.\n\n## Technologies\nDocker."
    s = split_sections(md)
    assert "Python" in s["skills"] and "Docker" in s["skills"]


def test_empty_sections_omitted_and_no_header_when_heading_first():
    s = split_sections("## Skills\nExcel.")
    assert "header" not in s
    assert list(s) == ["skills"]


def test_key_constants_cover_spec_taxonomy():
    assert set(OBJECTIVE_KEYS) == {"skills", "experience", "education", "certifications"}
    assert set(FUZZY_KEYS) == {"summary", "responsibilities", "achievements", "header"}
```

- [ ] **Step 3: Run tests to verify they fail**

Run: `uv run pytest tests/test_sections.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.hr_ijp_filter.sections'`

- [ ] **Step 4: Implement the splitter**

Create `src/hr_ijp_filter/sections.py`:

```python
import re

OBJECTIVE_KEYS = ("skills", "experience", "education", "certifications")
FUZZY_KEYS = ("summary", "responsibilities", "achievements", "header")

_SYNONYMS = {
    "skills": {"skills", "technical skills", "core competencies", "key skills",
               "technologies", "tech stack"},
    "experience": {"experience", "work experience", "professional experience",
                   "employment history", "work history", "career history"},
    "education": {"education", "academic background", "qualifications", "academics"},
    "certifications": {"certifications", "certificates", "licenses", "courses"},
    "summary": {"summary", "professional summary", "objective", "career objective",
                "profile", "about", "about me"},
    "responsibilities": {"responsibilities", "roles and responsibilities"},
    "achievements": {"achievements", "accomplishments", "awards", "honors"},
}
_LOOKUP = {syn: key for key, syns in _SYNONYMS.items() for syn in syns}

_MD_HEADING = re.compile(r"^#{1,4}\s+(.+)$")
_BOLD_LINE = re.compile(r"^\*\*(.+?)\*\*:?\s*$")


def _heading_key(line: str) -> str | None:
    stripped = line.strip()
    m = _MD_HEADING.match(stripped) or _BOLD_LINE.match(stripped)
    text = (m.group(1) if m else stripped).strip().rstrip(":").strip().lower()
    # ponytail: exact synonym match only; fuzzy heading matching if real resumes miss too often
    return _LOOKUP.get(text)


def split_sections(md: str) -> dict[str, str]:
    """Markdown in, canonical sections out. Values stay markdown; no text is dropped."""
    sections: dict[str, list[str]] = {}
    current = "header"
    for line in md.split("\n"):
        key = _heading_key(line)
        if key:
            current = key
            sections.setdefault(current, [])
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_sections.py -v`
Expected: 6 passed

---

### Task 2: `ingestion.py` — file → markdown, preprocessing, engine logic

**Files:**
- Create: `src/hr_ijp_filter/ingestion.py`
- Test: `tests/test_ingestion.py`

**Interfaces:**
- Consumes: nothing from other tasks.
- Produces: `to_markdown(filename: str, data: bytes) -> str`, `preprocess(md: str) -> str`, `class IngestionError(Exception)` in `src/hr_ijp_filter/ingestion.py`. Task 4 imports `to_markdown` and `IngestionError`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_ingestion.py`:

```python
import io
import zipfile

import pymupdf
import pytest

from src.hr_ijp_filter.ingestion import IngestionError, preprocess, to_markdown


def make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx(paragraphs: list[str]) -> bytes:
    body = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType='
        '"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
        '2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
    return buf.getvalue()


def test_pdf_converts_to_markdown():
    md = to_markdown("cv.pdf", make_pdf("Jane Doe\nWorkday and Excel expert."))
    assert "Workday" in md


def test_docx_converts_to_markdown():
    md = to_markdown("cv.docx", make_docx(["Jane Doe", "HRBP at Acme Corp"]))
    assert "Acme Corp" in md


def test_unsupported_extension_rejected():
    with pytest.raises(IngestionError, match="unsupported"):
        to_markdown("cv.txt", b"plain text")


def test_corrupt_pdf_rejected():
    with pytest.raises(IngestionError, match="PDF"):
        to_markdown("cv.pdf", b"not a pdf at all")


def test_empty_pdf_rejected():
    with pytest.raises(IngestionError, match="no extractable text"):
        to_markdown("cv.pdf", make_pdf(" "))


def test_preprocess_dehyphenates_and_strips_page_numbers():
    md = "manage-\nment skills\n\nPage 2 of 3\n\nreal line"
    out = preprocess(md)
    assert "management skills" in out
    assert "Page 2 of 3" not in out


def test_preprocess_normalizes_bullets_and_strips_images():
    md = "• Python\n· Docker\n![photo](data:image/png;base64,AAAA)\n[site](https://x.y)"
    out = preprocess(md)
    assert "- Python" in out and "- Docker" in out
    assert "base64" not in out
    assert "site" in out and "https://x.y" not in out


def test_preprocess_removes_repeated_headers_and_collapses_blanks():
    page = "Jane Doe - Confidential\ncontent {}\n\n\n\n"
    md = "".join(page.format(i) for i in range(3))
    out = preprocess(md)
    assert "Confidential" not in out
    assert "\n\n\n" not in out
    assert "content 0" in out and "content 2" in out
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_ingestion.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'src.hr_ijp_filter.ingestion'`

- [ ] **Step 3: Implement ingestion**

Create `src/hr_ijp_filter/ingestion.py`:

```python
import io
import re
from collections import Counter

import pymupdf
import pymupdf4llm
from markitdown import MarkItDown, StreamInfo


class IngestionError(Exception):
    pass


# OCR strategy: pymupdf4llm auto-OCRs pages with no selectable text when an
# engine is installed (Tesseract in the Docker image). Tesseract runs
# in-process, per page, stateless — there is no instance to launch, pool, or
# keep warm. If we ever switch to an onnx engine (RapidOCR/PaddleOCR), load
# its model ONCE here at module level, mirroring _MARKITDOWN below.
_MARKITDOWN = MarkItDown(enable_plugins=False)  # built once, reused every call

_IMAGE_TAG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_PAGE_NUMBER = re.compile(r"^\s*(page\s*)?\d+(\s*(of|/)\s*\d+)?\s*$", re.IGNORECASE)
_BULLET = re.compile(r"^[ \t]*[•·▪◦*][ \t]+", re.MULTILINE)


def preprocess(md: str) -> str:
    md = md.replace("\r\n", "\n").replace("\u00a0", " ")  # nbsp -> space
    md = _IMAGE_TAG.sub("", md)
    md = _LINK.sub(r"\1", md)
    md = _HYPHEN_BREAK.sub(r"\1\2", md)
    lines = [line.rstrip() for line in md.split("\n")]
    lines = [line for line in lines if not _PAGE_NUMBER.match(line)]
    # running headers/footers: short non-heading, non-bullet lines repeated 3+ times
    counts = Counter(
        line for line in lines
        if 0 < len(line) <= 60 and not line.startswith(("#", "-", "*"))
    )
    repeated = {line for line, n in counts.items() if n >= 3}
    lines = [line for line in lines if line not in repeated]
    md = "\n".join(lines)
    md = _BULLET.sub("- ", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def _pdf_to_markdown(data: bytes) -> str:
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            return pymupdf4llm.to_markdown(doc)
    except Exception as e:
        raise IngestionError(f"could not parse PDF ({e.__class__.__name__})") from e


def _docx_to_markdown(data: bytes) -> str:
    try:
        result = _MARKITDOWN.convert_stream(
            io.BytesIO(data), stream_info=StreamInfo(extension=".docx")
        )
        return result.text_content
    except Exception as e:
        raise IngestionError(f"could not parse DOCX ({e.__class__.__name__})") from e


def to_markdown(filename: str, data: bytes) -> str:
    name = filename.lower()
    if name.endswith(".pdf"):
        md = _pdf_to_markdown(data)
    elif name.endswith(".docx"):
        md = _docx_to_markdown(data)
    else:
        raise IngestionError("unsupported file type (need .pdf or .docx)")
    md = preprocess(md)
    if not md:
        raise IngestionError("no extractable text (scanned without OCR engine, or empty document)")
    return md
```

Note for the implementer: if `StreamInfo` has no `extension` kwarg in the installed markitdown version, check `uv run python -c "from markitdown import StreamInfo; help(StreamInfo)"` and use the matching field name (some versions call it `extension`, older ones `file_extension` on `convert_stream` directly). Adjust the one call site, nothing else.

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_ingestion.py -v`
Expected: 8 passed

---

### Task 3: `db.py` — Postgres storage

**Files:**
- Create: `src/hr_ijp_filter/db.py`
- Test: `tests/test_db_integration.py`

**Interfaces:**
- Consumes: `ConfigurationError` from `src/hr_ijp_filter/services.py` (already exists).
- Produces: `insert_resume(filename: str, raw_markdown: str, sections: dict[str, str]) -> uuid.UUID` and `get_resume(resume_id: uuid.UUID) -> dict | None` in `src/hr_ijp_filter/db.py`. Task 4 imports both. Both raise `ConfigurationError` when `DATABASE_URL` is unset and `psycopg.OperationalError` when the DB is unreachable.

- [ ] **Step 1: Write the failing test**

Create `tests/test_db_integration.py`:

```python
"""Integration test — runs only when DATABASE_URL points at a reachable Postgres:

    docker compose up -d db
    DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run pytest tests/test_db_integration.py -v
"""

import os
import uuid

import pytest

pytestmark = pytest.mark.skipif(
    not os.environ.get("DATABASE_URL"), reason="needs DATABASE_URL"
)


def test_insert_get_roundtrip():
    from src.hr_ijp_filter.db import get_resume, insert_resume

    rid = insert_resume("cv.pdf", "# Jane", {"header": "# Jane", "skills": "Excel"})
    assert isinstance(rid, uuid.UUID)
    row = get_resume(rid)
    assert row is not None
    assert row["filename"] == "cv.pdf"
    assert row["sections"]["skills"] == "Excel"
    assert row["status"] == "ok"


def test_get_unknown_returns_none():
    from src.hr_ijp_filter.db import get_resume

    assert get_resume(uuid.uuid4()) is None
```

- [ ] **Step 2: Run test to verify behavior**

Run: `uv run pytest tests/test_db_integration.py -v` (no DATABASE_URL set)
Expected: 2 skipped. (The real pass/fail check happens in Task 5 once compose exists; the module must still import cleanly.)

- [ ] **Step 3: Implement db.py**

Create `src/hr_ijp_filter/db.py`:

```python
import os
import uuid

import psycopg
from psycopg.types.json import Jsonb

from src.hr_ijp_filter.services import ConfigurationError

_SCHEMA = """
CREATE TABLE IF NOT EXISTS resumes (
    id uuid PRIMARY KEY,
    filename text NOT NULL,
    uploaded_at timestamptz NOT NULL DEFAULT now(),
    raw_markdown text NOT NULL,
    sections jsonb NOT NULL,
    status text NOT NULL DEFAULT 'ok'
)
"""
# Convention for later stages: OBJECTIVE_KEYS sections -> filter logic,
# FUZZY_KEYS sections -> pgvector embeddings (separate table, later build).

_schema_ready = False


def _connect() -> psycopg.Connection:
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        raise ConfigurationError("DATABASE_URL is not set")
    # ponytail: connection per call, no pool; add psycopg_pool if throughput matters
    return psycopg.connect(dsn)


def _ensure_schema(conn: psycopg.Connection) -> None:
    global _schema_ready
    if not _schema_ready:
        conn.execute(_SCHEMA)
        _schema_ready = True


def insert_resume(filename: str, raw_markdown: str, sections: dict[str, str]) -> uuid.UUID:
    rid = uuid.uuid4()
    with _connect() as conn:
        _ensure_schema(conn)
        conn.execute(
            "INSERT INTO resumes (id, filename, raw_markdown, sections) VALUES (%s, %s, %s, %s)",
            (rid, filename, raw_markdown, Jsonb(sections)),
        )
    return rid


def get_resume(resume_id: uuid.UUID) -> dict | None:
    with _connect() as conn:
        _ensure_schema(conn)
        row = conn.execute(
            "SELECT id, filename, uploaded_at, sections, status FROM resumes WHERE id = %s",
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
    }
```

- [ ] **Step 4: Verify import + full suite unaffected**

Run: `uv run python -c "from src.hr_ijp_filter.db import insert_resume, get_resume; print('ok')"` then `uv run pytest --ignore=tests/test_live.py -q`
Expected: `ok`; all existing tests still pass, db tests skipped.

---

### Task 4: Upload/fetch endpoints

**Files:**
- Modify: `src/hr_ijp_filter/models.py` (append models)
- Modify: `src/hr_ijp_filter/routes.py` (append endpoints)
- Test: `tests/test_resume_routes.py`

**Interfaces:**
- Consumes: `to_markdown`, `IngestionError` (Task 2); `split_sections` (Task 1); `insert_resume`, `get_resume` (Task 3); existing `ConfigurationError` and the `logger`/`HTTPException` pattern already in `routes.py`.
- Produces: `POST /resumes` and `GET /resumes/{resume_id}`; `ResumeUploadResult`, `ResumeUploadResponse` in `models.py`.

- [ ] **Step 1: Write the failing tests**

Create `tests/test_resume_routes.py`:

```python
import io
import uuid

from fastapi.testclient import TestClient

from main import app
from src.hr_ijp_filter.ingestion import IngestionError

client = TestClient(app)


def _files(n, name="cv.pdf"):
    return [("files", (name, io.BytesIO(b"%PDF-fake"), "application/pdf")) for _ in range(n)]


def _happy_mocks(monkeypatch):
    monkeypatch.setattr("src.hr_ijp_filter.routes.to_markdown", lambda name, data: "# md")
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.split_sections", lambda md: {"skills": "Excel"}
    )
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.insert_resume",
        lambda filename, raw_markdown, sections: uuid.UUID(int=1),
    )


def test_upload_single_ok(monkeypatch):
    _happy_mocks(monkeypatch)
    r = client.post("/resumes", files=_files(1))
    assert r.status_code == 200
    body = r.json()["results"][0]
    assert body["status"] == "ok"
    assert body["resume_id"] == str(uuid.UUID(int=1))
    assert body["sections"] == ["skills"]


def test_bad_file_isolated_in_batch(monkeypatch):
    _happy_mocks(monkeypatch)

    def flaky(name, data):
        if name == "bad.pdf":
            raise IngestionError("could not parse PDF (FileDataError)")
        return "# md"

    monkeypatch.setattr("src.hr_ijp_filter.routes.to_markdown", flaky)
    r = client.post("/resumes", files=_files(1) + _files(1, "bad.pdf"))
    assert r.status_code == 200
    by_name = {x["filename"]: x for x in r.json()["results"]}
    assert by_name["cv.pdf"]["status"] == "ok"
    assert by_name["bad.pdf"]["status"] == "failed"
    assert "PDF" in by_name["bad.pdf"]["reason"]


def test_zero_files_422():
    assert client.post("/resumes", files=[]).status_code == 422


def test_too_many_files_422(monkeypatch):
    _happy_mocks(monkeypatch)
    assert client.post("/resumes", files=_files(21)).status_code == 422


def test_oversize_file_422(monkeypatch):
    _happy_mocks(monkeypatch)
    big = [("files", ("cv.pdf", io.BytesIO(b"x" * (5 * 1024 * 1024 + 1)), "application/pdf"))]
    assert client.post("/resumes", files=big).status_code == 422


def test_get_resume_found(monkeypatch):
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.get_resume",
        lambda rid: {"id": str(rid), "filename": "cv.pdf", "uploaded_at": "2026-07-14T00:00:00",
                     "sections": {"skills": "Excel"}, "status": "ok"},
    )
    r = client.get(f"/resumes/{uuid.UUID(int=2)}")
    assert r.status_code == 200
    assert r.json()["filename"] == "cv.pdf"


def test_get_resume_404(monkeypatch):
    monkeypatch.setattr("src.hr_ijp_filter.routes.get_resume", lambda rid: None)
    assert client.get(f"/resumes/{uuid.uuid4()}").status_code == 404
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_resume_routes.py -v`
Expected: FAIL — `ImportError`/`AttributeError` (names not yet in `routes.py`) or 404s for missing endpoints.

- [ ] **Step 3: Add response models**

Append to `src/hr_ijp_filter/models.py`:

```python
class ResumeUploadResult(BaseModel):
    filename: str
    status: str  # "ok" | "failed"
    resume_id: str | None = None
    sections: list[str] | None = None
    reason: str | None = None


class ResumeUploadResponse(BaseModel):
    results: list[ResumeUploadResult]
```

- [ ] **Step 4: Add endpoints**

In `src/hr_ijp_filter/routes.py`, add imports at the top (merging with existing ones):

```python
import uuid

from fastapi import File, UploadFile
from psycopg import OperationalError

from src.hr_ijp_filter.db import get_resume, insert_resume
from src.hr_ijp_filter.ingestion import IngestionError, to_markdown
from src.hr_ijp_filter.models import ResumeUploadResponse, ResumeUploadResult
from src.hr_ijp_filter.sections import split_sections
```

Append the endpoints:

```python
MAX_FILES = 20
MAX_FILE_BYTES = 5 * 1024 * 1024


def _ingest_one(filename: str, data: bytes) -> ResumeUploadResult:
    try:
        md = to_markdown(filename, data)
        sections = split_sections(md)
        rid = insert_resume(filename, md, sections)
        return ResumeUploadResult(
            filename=filename, status="ok", resume_id=str(rid), sections=sorted(sections)
        )
    except IngestionError as e:
        return ResumeUploadResult(filename=filename, status="failed", reason=str(e))


@router.post("/resumes")
async def upload_resumes(files: list[UploadFile] = File(...)) -> ResumeUploadResponse:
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
            await run_in_threadpool(_ingest_one, name, data) for name, data in payloads
        ]
    except ConfigurationError:
        logger.exception("resume ingestion misconfigured")
        raise HTTPException(status_code=500, detail="server misconfigured")
    except OperationalError:
        logger.exception("database unreachable during resume ingestion")
        raise HTTPException(status_code=503, detail="database unavailable")
    return ResumeUploadResponse(results=results)


@router.get("/resumes/{resume_id}")
def fetch_resume(resume_id: uuid.UUID):
    try:
        row = get_resume(resume_id)
    except ConfigurationError:
        logger.exception("resume fetch misconfigured")
        raise HTTPException(status_code=500, detail="server misconfigured")
    except OperationalError:
        logger.exception("database unreachable during resume fetch")
        raise HTTPException(status_code=503, detail="database unavailable")
    if row is None:
        raise HTTPException(status_code=404, detail="resume not found")
    return row
```

(`HTTPException`, `logger`, `run_in_threadpool`, and `ConfigurationError` are already imported in `routes.py` from the job-posting endpoints.)

- [ ] **Step 5: Run tests to verify they pass**

Run: `uv run pytest tests/test_resume_routes.py -v`
Expected: 7 passed

- [ ] **Step 6: Full suite**

Run: `uv run pytest --ignore=tests/test_live.py -q`
Expected: everything passes; db integration tests skipped (no DATABASE_URL).

---

### Task 5: Dockerize everything + docs + end-to-end verification

**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yml`
- Modify: `REFERENCE.md` (new endpoints, modules, env vars, running section)

**Interfaces:**
- Consumes: the complete app from Tasks 1–4.
- Produces: `docker compose up -d` brings up db + app; documented in REFERENCE.md.

- [ ] **Step 1: Write Dockerfile**

Create `Dockerfile`:

```dockerfile
FROM python:3.14-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends tesseract-ocr \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /usr/local/bin/uv

WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev

COPY main.py ./
COPY src ./src

CMD ["uv", "run", "--no-sync", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 2: Write docker-compose.yml**

Create `docker-compose.yml`:

```yaml
services:
  db:
    image: pgvector/pgvector:pg17
    environment:
      POSTGRES_USER: ijp
      POSTGRES_PASSWORD: ijp
      POSTGRES_DB: ijp
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ijp -d ijp"]
      interval: 5s
      timeout: 3s
      retries: 10
  app:
    build: .
    ports:
      - "8000:8000"
    env_file: .env
    environment:
      DATABASE_URL: postgresql://ijp:ijp@db:5432/ijp
    depends_on:
      db:
        condition: service_healthy

volumes:
  pgdata:
```

- [ ] **Step 3: Validate compose file + build**

Run: `docker compose config -q && docker compose build`
Expected: config silent (valid); image builds. If docker is unavailable in this environment, record that in the report and continue — the user runs compose themselves.

- [ ] **Step 4: End-to-end check (only if docker available)**

Run:
```bash
docker compose up -d
sleep 8
DATABASE_URL=postgresql://ijp:ijp@localhost:5432/ijp uv run pytest tests/test_db_integration.py -v
curl -s http://localhost:8000/ && echo
docker compose down
```
Expected: 2 passed; `{"Hello":"World"}`. (Resume upload E2E happens via /docs manually — binary multipart via curl is possible but the integration test + route tests already cover the chain.)

- [ ] **Step 5: Update REFERENCE.md**

Make these edits to `REFERENCE.md`:

1. Project structure tree: add `Dockerfile`, `docker-compose.yml`, and under `src/hr_ijp_filter/`: `ingestion.py  # file -> markdown (+auto OCR), preprocessing`, `sections.py  # rule-based section splitter`, `db.py  # Postgres storage (psycopg)`.

2. Models table — add rows:

```markdown
| `ResumeUploadResult` | `filename`, `status`, `resume_id`, `sections`, `reason` | `str`, `str`, `str \| None`, `list[str] \| None`, `str \| None` |
| `ResumeUploadResponse` | `results` | `list[ResumeUploadResult]` |
```

3. Services/business-logic section — add a table for the new modules:

```markdown
## `src/hr_ijp_filter/ingestion.py`, `sections.py`, `db.py` — resume ingestion

| Function | Input | Output | Description |
| --- | --- | --- | --- |
| `to_markdown` | filename, file bytes | markdown `str` | PDF via pymupdf4llm (auto-OCR when Tesseract present), DOCX via markitdown; preprocesses; raises `IngestionError` |
| `preprocess` | markdown `str` | markdown `str` | dehyphenation, page-number/header/footer removal, bullet + whitespace normalization |
| `split_sections` | markdown `str` | `dict[str, str]` | heading-synonym splitter; objective keys (skills/experience/education/certifications) + fuzzy keys (summary/responsibilities/achievements/header) |
| `insert_resume` | filename, markdown, sections | `uuid.UUID` | stores row in Postgres `resumes` table |
| `get_resume` | `uuid.UUID` | `dict \| None` | fetches stored resume |
```

4. Routes section — add:

```markdown
### `POST /resumes`
- **Request body:** multipart form, field `files`: 1–20 files, `.pdf`/`.docx`, ≤5 MB each.
- **Response:** `{"results": [{filename, status: "ok"|"failed", resume_id?, sections?, reason?}]}` — one bad file doesn't fail the batch; `422` for 0/>20 files or oversize; `500` misconfigured; `503` database unavailable.
- **Purpose:** Bulk/single resume ingestion: file → markdown (auto-OCR for scans in Docker) → sections → Postgres.

### `GET /resumes/{resume_id}`
- **Response:** `{id, filename, uploaded_at, sections, status}`; `404` if unknown.
```

5. Env vars / dependencies / running — add `DATABASE_URL` (required for resume endpoints; compose sets it for the app service; local dev: `postgresql://ijp:ijp@localhost:5432/ijp`), dependency rows for `pymupdf4llm`, `markitdown[docx]`, `psycopg[binary]`, and in Running:

```markdown
docker compose up -d          # full stack: Postgres (pgvector-ready) + API on :8000
docker compose up -d db       # DB only; then run the app locally with uv
```

- [ ] **Step 6: Final full suite**

Run: `uv run pytest --ignore=tests/test_live.py -q`
Expected: all pass (db tests skip unless DATABASE_URL is exported).
