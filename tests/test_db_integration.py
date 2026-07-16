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

from src.hr_ijp_filter.db import (  # noqa: E402
    bm25_search,
    get_resume,
    insert_resume,
    resumes_requiring_extraction,
    update_resume_extraction,
)


def test_insert_get_roundtrip():
    from src.hr_ijp_filter.db import get_resume, insert_resume

    rid = insert_resume(
        "cv.pdf", "# Jane", {"header": "# Jane", "skills": "Excel"}, "Excel"
    )
    assert isinstance(rid, uuid.UUID)
    row = get_resume(rid)
    assert row is not None
    assert row["filename"] == "cv.pdf"
    assert row["sections"]["skills"] == "Excel"
    assert row["status"] == "ok"


def test_get_unknown_returns_none():
    from src.hr_ijp_filter.db import get_resume

    assert get_resume(uuid.uuid4()) is None


def test_bm25_search_ranks_keyword_match_first():
    from src.hr_ijp_filter.db import bm25_search, insert_resume

    kube_id = insert_resume(
        "kube.pdf", "raw", {"skills": "kubernetes docker terraform", "experience": "platform team"},
        "kubernetes docker terraform platform team",
    )
    hr_id = insert_resume(
        "hr.pdf", "raw", {"skills": "workday employee relations", "experience": "hrbp"},
        "workday employee relations hrbp",
    )
    results = bm25_search('"kubernetes" OR "terraform"', limit=200)
    ids = [r[0] for r in results]
    assert kube_id in ids
    assert hr_id not in ids


def test_embeddings_roundtrip_and_vector_search():
    from src.hr_ijp_filter.db import insert_embeddings, insert_resume, vector_search

    a = insert_resume("a.pdf", "raw", {"summary": "text"}, "text")
    b = insert_resume("b.pdf", "raw", {"summary": "text"}, "text")
    model = f"test-model-{uuid.uuid4().hex[:8]}"
    insert_embeddings(a, [("summary", model, 3, [1.0, 0.0, 0.0], "text a")])
    insert_embeddings(b, [("summary", model, 3, [0.0, 1.0, 0.0], "text b")])
    results = vector_search([1.0, 0.0, 0.0], model, limit=5)
    assert results[0][0] == a          # exact direction match ranks first
    assert results[0][1] < results[1][1]  # smaller cosine distance first


def test_get_search_texts():
    from src.hr_ijp_filter.db import get_search_texts, insert_resume

    rid = insert_resume("c.pdf", "raw", {"skills": "python sql"}, "python sql")
    texts = get_search_texts([rid])
    assert "python sql" in texts[rid]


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
