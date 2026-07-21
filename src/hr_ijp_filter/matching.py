import re
from collections import defaultdict

from src.hr_ijp_filter.db import bm25_search, get_filenames, get_search_texts, vector_search
from src.hr_ijp_filter.embeddings import MODEL_NAME, embed
from src.hr_ijp_filter.models import JobProfile, MatchResult, ResumeProfile
from src.hr_ijp_filter.sections import OBJECTIVE_KEYS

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


def profile_search_text(profile: ResumeProfile) -> str:
    """BM25 document text from the extracted objective profile (summary stays vector-side).
    Canonical skill names only — variant matching comes from the JD-side aliases in the query."""
    parts = (
        profile.skills + profile.titles + profile.companies
        + profile.education + profile.certifications
    )
    return " ".join(parts)


def raw_search_text(sections: dict[str, str]) -> str:
    """Fallback BM25 text for requires_extraction rows — the old generated-column logic."""
    return " ".join(sections.get(k, "") for k in OBJECTIVE_KEYS)


def _term_matches(term: str, haystack: str) -> bool:
    pattern = rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])"
    return re.search(pattern, haystack) is not None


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
                matched_keywords=[t for t in terms if _term_matches(t, haystack)],
            )
        )
    return results
