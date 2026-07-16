from src.hr_ijp_filter.models import (
    JOB_SCOPES,
    JobProfile,
    Keyword,
    MatchRequest,
    ResumeProfile,
    ResumeSkill,
    ResumeUploadResult,
    RetryExtractionResponse,
)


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
