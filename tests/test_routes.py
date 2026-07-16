from fastapi.testclient import TestClient

from main import app
from src.hr_ijp_filter.models import JobProfile, Keyword
from src.hr_ijp_filter.services import ConfigurationError, ExtractionError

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
    assert r.json()["detail"] == "keyword extraction failed"


def test_job_description_returns_500_on_configuration_error(monkeypatch):
    def boom(text):
        raise ConfigurationError("OPENROUTER_API_KEY is not set")

    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_job_profile", boom)
    r = client.post("/jobDescription", json={"job_description": "need a python dev"})
    assert r.status_code == 500
    assert "OPENROUTER" not in r.json()["detail"]


def test_job_description_rejects_empty_body():
    r = client.post("/jobDescription", json={"job_description": ""})
    assert r.status_code == 422


def test_text_endpoint_accepts_raw_multiline_paste(monkeypatch):
    seen = {}

    def fake_extract(text):
        seen["text"] = text
        return PROFILE

    monkeypatch.setattr("src.hr_ijp_filter.routes.extract_job_profile", fake_extract)
    posting = "Senior Backend Engineer\n\n- 4+ years Python\n- Django, PostgreSQL"
    r = client.post(
        "/jobDescription/text", content=posting, headers={"Content-Type": "text/plain"}
    )
    assert r.status_code == 200
    assert r.json()["must_have"] == [{"keyword": "python", "aliases": []}]
    assert seen["text"] == posting


def test_text_endpoint_rejects_empty_body():
    r = client.post(
        "/jobDescription/text", content="  \n ", headers={"Content-Type": "text/plain"}
    )
    assert r.status_code == 422
