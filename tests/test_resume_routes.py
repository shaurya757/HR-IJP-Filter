import io
import uuid

from fastapi.testclient import TestClient

from main import app
from src.hr_ijp_filter.ingestion import IngestionError

client = TestClient(app)


def _files(n, name="cv.pdf"):
    return [("files", (name, io.BytesIO(b"%PDF-fake"), "application/pdf")) for _ in range(n)]


def _happy_mocks(monkeypatch):
    monkeypatch.setattr("src.hr_ijp_filter.routes.to_markdown", lambda name, data: ("# md", False))
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.split_sections", lambda md: {"skills": "Excel"}
    )
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.extract_resume_profile", lambda md: _PROFILE
    )
    monkeypatch.setattr("src.hr_ijp_filter.routes.embed", lambda texts: [[0.0] * 3 for _ in texts])
    monkeypatch.setattr("src.hr_ijp_filter.routes.insert_embeddings", lambda rid, rows: None)
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.insert_resume",
        lambda filename, raw_markdown, sections, search_text, **kw: uuid.UUID(int=1),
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
        return ("# md", False)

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


def test_db_error_isolated_per_file(monkeypatch):
    import psycopg

    _happy_mocks(monkeypatch)

    calls = {"n": 0}

    def flaky_insert(filename, raw_markdown, sections, search_text, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise psycopg.OperationalError("connection refused")
        return uuid.UUID(int=1)

    monkeypatch.setattr("src.hr_ijp_filter.routes.insert_resume", flaky_insert)
    r = client.post("/resumes", files=_files(2))
    assert r.status_code == 200
    statuses = [x["status"] for x in r.json()["results"]]
    assert statuses == ["failed", "ok"]
    failed = r.json()["results"][0]
    assert failed["reason"] == "storage error"
    assert "connection" not in failed["reason"]


def test_configuration_error_still_500(monkeypatch):
    from src.hr_ijp_filter.services import ConfigurationError

    _happy_mocks(monkeypatch)

    def boom(filename, raw_markdown, sections, search_text, **kw):
        raise ConfigurationError("DATABASE_URL is not set")

    monkeypatch.setattr("src.hr_ijp_filter.routes.insert_resume", boom)
    r = client.post("/resumes", files=_files(1))
    assert r.status_code == 500
    assert r.json()["detail"] == "server misconfigured"


from src.hr_ijp_filter.models import ResumeProfile
from src.hr_ijp_filter.services import ExtractionError

_PROFILE = ResumeProfile(
    skills=["python"],
    total_years_experience=2.0, companies=[], titles=[], education=[],
    certifications=[], summary="Engineer.",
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


def test_upload_junk_profile_treated_as_extraction_failure(monkeypatch):
    """Junk profile (skills=[], summary="") fails the gate and is stored degraded."""
    inserted = {}
    _patch_happy_path(monkeypatch, inserted)

    junk = ResumeProfile(
        skills=[], total_years_experience=None, companies=[], titles=[],
        education=[], certifications=[], summary="",
    )
    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_resume_profile", lambda md: junk)
    r = client.post("/resumes", files=[("files", _PDF_FILES["files"])])
    result = r.json()["results"][0]
    assert result["status"] == "ok"
    assert result["extracted"] is False
    assert inserted["requires_extraction"] is True
    assert inserted["profile"] is None


def test_retry_extraction_per_row_failure_skipped(monkeypatch):
    """Extraction fails for first row, succeeds for second. Only second gets updated."""
    rid1 = uuid.uuid4()
    rid2 = uuid.uuid4()
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.resumes_requiring_extraction",
        lambda: [(rid1, "# md1"), (rid2, "# md2")]
    )

    call_count = {"n": 0}
    def extraction_with_failure(md):
        call_count["n"] += 1
        if call_count["n"] == 1:
            raise ExtractionError("failed")
        return _PROFILE

    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_resume_profile", extraction_with_failure)

    updated = []
    def track_updates(r, p, s):
        updated.append(r)

    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.update_resume_extraction", track_updates
    )
    monkeypatch.setattr("src.hr_ijp_filter.routes.embed", lambda texts: [[0.0] * 3 for _ in texts])
    monkeypatch.setattr("src.hr_ijp_filter.routes.insert_embeddings", lambda rid, rows: None)

    r = client.post("/resumes/retry-extraction")
    assert r.status_code == 200
    assert r.json() == {"attempted": 2, "succeeded": 1}
    assert updated == [rid2]


def test_retry_extraction_junk_profile_not_counted(monkeypatch):
    """Junk profile is not counted as a success and doesn't trigger update."""
    rid = uuid.uuid4()
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.resumes_requiring_extraction", lambda: [(rid, "# md")]
    )

    junk = ResumeProfile(
        skills=[], total_years_experience=None, companies=[], titles=[],
        education=[], certifications=[], summary="",
    )
    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_resume_profile", lambda md: junk)

    updated = []
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.update_resume_extraction",
        lambda r, p, s: updated.append(r)
    )

    r = client.post("/resumes/retry-extraction")
    assert r.status_code == 200
    assert r.json() == {"attempted": 1, "succeeded": 0}
    assert len(updated) == 0


def test_retry_extraction_database_error_503(monkeypatch):
    """Database unavailable during retry extraction returns 503."""
    import psycopg

    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.resumes_requiring_extraction",
        lambda: (_ for _ in ()).throw(psycopg.OperationalError("db unavailable"))
    )

    r = client.post("/resumes/retry-extraction")
    assert r.status_code == 503
    assert r.json()["detail"] == "database unavailable"


def test_batch_ingestion_runs_concurrently(monkeypatch):
    import time as _time

    inserted = {}
    _patch_happy_path(monkeypatch, inserted)

    def slow_extract(md):
        _time.sleep(0.3)
        return _PROFILE

    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_resume_profile", slow_extract)
    files = [("files", (f"cv{i}.pdf", b"%PDF fake", "application/pdf")) for i in range(3)]
    t = _time.perf_counter()
    r = client.post("/resumes", files=files)
    elapsed = _time.perf_counter() - t
    assert r.status_code == 200
    names = [x["filename"] for x in r.json()["results"]]
    assert names == ["cv0.pdf", "cv1.pdf", "cv2.pdf"]  # gather preserves input order
    assert elapsed < 0.75, f"batch took {elapsed:.2f}s — sequential would be >=0.9s"


def test_retry_extraction_runs_concurrently(monkeypatch):
    import time as _time

    rows = [(uuid.uuid4(), f"md {i}") for i in range(3)]
    monkeypatch.setattr("src.hr_ijp_filter.routes.resumes_requiring_extraction", lambda: rows)

    def slow_extract(md):
        _time.sleep(0.3)
        return _PROFILE

    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_resume_profile", slow_extract)
    monkeypatch.setattr("src.hr_ijp_filter.routes.update_resume_extraction", lambda r, p, s: None)
    monkeypatch.setattr("src.hr_ijp_filter.routes.embed", lambda texts: [[0.0] * 3 for _ in texts])
    monkeypatch.setattr("src.hr_ijp_filter.routes.insert_embeddings", lambda rid, rows: None)
    t = _time.perf_counter()
    r = client.post("/resumes/retry-extraction")
    elapsed = _time.perf_counter() - t
    assert r.json() == {"attempted": 3, "succeeded": 3}
    assert elapsed < 0.75, f"retry took {elapsed:.2f}s — sequential would be >=0.9s"


def test_filename_sanitized_before_storage(monkeypatch):
    inserted = {}
    _patch_happy_path(monkeypatch, inserted)
    weird = 'Manager Sourcing, Procurement; "Material"\\Management.pdf'
    r = client.post("/resumes", files=[("files", (weird, b"%PDF fake", "application/pdf"))])
    assert r.status_code == 200
    stored = r.json()["results"][0]["filename"]
    assert stored == inserted["filename"]
    for ch in ',";\\':
        assert ch not in stored
    assert stored.endswith(".pdf")


def test_filename_path_traversal_stripped(monkeypatch):
    inserted = {}
    _patch_happy_path(monkeypatch, inserted)
    r = client.post("/resumes", files=[("files", ("../../etc/passwd.pdf", b"%PDF", "application/pdf"))])
    assert r.json()["results"][0]["filename"] == "passwd.pdf"


def test_fetch_resume_raw(monkeypatch):
    monkeypatch.setattr("src.hr_ijp_filter.routes.get_resume_raw", lambda rid: "# Raw resume text")
    r = client.get(f"/resumes/{uuid.uuid4()}/raw")
    assert r.status_code == 200
    assert r.text == "# Raw resume text"
    assert r.headers["content-type"].startswith("text/plain")


def test_fetch_resume_raw_404(monkeypatch):
    monkeypatch.setattr("src.hr_ijp_filter.routes.get_resume_raw", lambda rid: None)
    assert client.get(f"/resumes/{uuid.uuid4()}/raw").status_code == 404
