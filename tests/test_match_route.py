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
        "src.hr_ijp_filter.routes.run_match",
        lambda profile, top_k, query_text, job_scope: [RESULT],
    )
    r = client.post("/match", json={"job_profile": PROFILE.model_dump(), "top_k": 5})
    assert r.status_code == 200
    assert r.json()["results"][0]["matched_keywords"] == ["kubernetes"]


def test_match_with_raw_description_extracts_first(monkeypatch):
    monkeypatch.setattr(
        "src.hr_ijp_filter.routes.extract_job_profile", lambda text: PROFILE
    )
    seen = {}

    def fake_match(profile, top_k, query_text, job_scope):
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
