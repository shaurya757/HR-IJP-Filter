import uuid
from unittest.mock import patch

from src.hr_ijp_filter.matching import build_bm25_query, match, profile_search_text, raw_search_text, rrf
from src.hr_ijp_filter.models import JobProfile, Keyword, ResumeProfile, ResumeSkill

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


def test_matched_keywords_respect_word_boundaries():
    from src.hr_ijp_filter.matching import _term_matches

    assert _term_matches("go", "go developer with golang experience")
    assert not _term_matches("go", "google algorithms background")
    assert _term_matches("c++", "systems work in c++ and rust")
    assert _term_matches("node.js", "built node.js services")
    assert not _term_matches("java", "javascript only")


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
