# Hybrid Resume Matching (BM25 + Vectors) — Design

**Date:** 2026-07-14
**Status:** Approved (pending user review)

## Goal

Rank the stored resume pool against a job posting: true BM25 lexical matching over objective sections (index-side, pool scale is tens of thousands+), pgvector semantic similarity over embedded fuzzy sections, fused with Reciprocal Rank Fusion. Sets up the later LLM re-rank stage without blocking it.

## Decisions already made

- BM25 and vector legs run **in parallel over the same pool and are rank-fused** — not a funnel (a funnel lets lexical misses kill semantic matches).
- **RRF** over weighted score blending: BM25 scores and cosine similarities are on incomparable scales; rank fusion needs no calibration or tuning.
- **Embeddings are swap-ready**: every embedding row stores model name + dims. First implementation is local `sentence-transformers` BGE-small (module-level singleton, same pattern as markitdown/Tesseract) — consistent with the local-only rule; company-hosted model later = one function body.
- **ParadeDB** replaces `pgvector/pgvector:pg17` as the compose db image: it is Postgres + `pg_search` (true BM25) + `pgvector` in one image. Fallback if ParadeDB misbehaves: plain Postgres FTS (`tsvector`/`ts_rank_cd`), ~90% quality, zero image change.

## Out of scope (deliberate)

- **Column-aware extraction** (two-column resumes interleave section content — user chose to skip; revisit when real damage shows). Design sketch preserved: text pages → x-cluster `get_text("blocks")`; OCR pages → whitespace-gutter split before OCR; split only when a gutter spans ≥70% of page height.
- **Stage-0 hard filters** (min years, education knockouts): the objective fields aren't derived from resumes yet. The match SQL leaves a WHERE slot.
- LLM re-ranking (next build, consumes this build's top-K).
- Cross-encoder re-rankers, per-section BM25 weight matrices, storing match results, RRF k tuning, `projects` section key (taxonomy call still open).

## Components

### Storage (`db.py` + compose)

- compose `db` image → ParadeDB (current stable tag). `CREATE EXTENSION IF NOT EXISTS pg_search; CREATE EXTENSION IF NOT EXISTS vector;` at schema init.
- `resumes` gains generated/materialized `search_text` (concatenation of objective sections: skills, experience, education, certifications) with a `pg_search` BM25 index.
- New table:

```sql
CREATE TABLE resume_embeddings (
    resume_id uuid REFERENCES resumes(id) ON DELETE CASCADE,
    section_key text NOT NULL,          -- summary | responsibilities | achievements
    model text NOT NULL,
    dims int NOT NULL,
    embedding vector NOT NULL,
    text_snapshot text NOT NULL,
    PRIMARY KEY (resume_id, section_key, model)
);
```

No vector index initially: HNSW requires a fixed-dims column (`vector(384)`), which conflicts with the swap-ready untyped column. Exact cosine scan is milliseconds at tens-of-thousands scale; add a typed column + HNSW only when the pool outgrows exact scan.

### `embeddings.py`

- `embed(texts: list[str]) -> list[list[float]]`, plus `MODEL_NAME`, `DIMS` constants.
- First implementation: `sentence-transformers` BGE-small, loaded once at module level. CPU works in Docker; GPU used automatically when available locally.
- Ingestion hook: after `insert_resume`, embed available fuzzy sections and insert rows. Resume with no fuzzy sections gets no embedding rows (vector leg simply won't rank it).

### `matching.py`

- `match(profile: JobProfile, top_k: int = 20) -> list[MatchResult]`:
  1. **BM25 leg**: query from must_have + nice_to_have keywords **and their aliases**, must_have terms boosted; top-200 ranks from the BM25 index over `search_text`.
  2. **Vector leg**: embed the query text once — the raw posting text when provided; if the caller sent only a pre-extracted `JobProfile`, the concatenation of its keywords + aliases. pgvector cosine top-200 over `resume_embeddings`; best-section similarity per resume.
  3. **RRF**: `score = Σ 1/(60 + rank_leg)` across both legs; missing from a leg contributes nothing.
  4. Return top-K with evidence: `{resume_id, filename, fused_score, bm25_rank, vector_rank, matched_keywords}`.

### Routes

- `POST /match` — body: `{job_description: str}` (runs existing LLM extraction first) or `{job_profile: JobProfile}` (pre-extracted). Optional `top_k`. Returns ranked list with per-leg evidence. Errors follow existing conventions (generic client messages, server-side logging; 502 extraction, 500 misconfig, 503 db).

## New dependencies

`sentence-transformers` (runtime). ParadeDB is an image swap, not a Python dependency.

## Error handling

- Embedding model load failure → `ConfigurationError` → 500 (logged).
- BM25 index missing / extension absent → 503 with logged detail.
- Resumes ingested before this build have no embeddings: `POST /match` still works (BM25-only ranks); a small backfill script/endpoint embeds existing rows.

## Testing

- `test_matching.py`: RRF fusion math (pure function), query construction from JobProfile (aliases included, must_have boosted), evidence shape.
- `test_embeddings.py`: embed() returns DIMS-length vectors; deterministic for same input.
- DB integration (skipif `DATABASE_URL`, compose ParadeDB): BM25 round-trip (insert resumes, keyword query ranks the obvious match first), vector round-trip, full `/match` with seeded fixtures.
- Real-data check: match a sample posting against the ingested real resumes, eyeball stored evidence (per the "check actual data, not just tests" rule).
