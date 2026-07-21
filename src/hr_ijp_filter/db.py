import os
import uuid

import psycopg
from psycopg.types.json import Jsonb

from src.hr_ijp_filter.services import ConfigurationError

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
        status text NOT NULL DEFAULT 'ok',
        job_scope text NOT NULL DEFAULT 'all',
        profile jsonb,
        requires_extraction boolean NOT NULL DEFAULT false,
        ocr_used boolean NOT NULL DEFAULT false,
        search_text text NOT NULL DEFAULT ''
    )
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
# search_text is app-written (was DB-generated): profile-derived text when the LLM
# profile exists, raw objective sections as fallback for requires_extraction rows.
# Schema v2 is incompatible with v1 volumes — `docker compose down -v` to re-init.
# ponytail: no HNSW index — exact cosine scan is milliseconds at tens-of-thousands
# scale, and an untyped vector column stays model/dims-agnostic. Add a typed
# column + HNSW when the pool outgrows exact scan.
# Embeddings come from the LLM profile's summary field;
# search_text comes from the extracted profile (raw objective sections as fallback).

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
        for stmt in _SCHEMA_STATEMENTS:
            conn.execute(stmt)
        _schema_ready = True


def _vec_literal(vec: list[float]) -> str:
    return "[" + ",".join(str(x) for x in vec) + "]"


def insert_resume(
    filename: str,
    raw_markdown: str,
    sections: dict[str, str],
    search_text: str,
    *,
    job_scope: str = "all",
    profile: dict | None = None,
    requires_extraction: bool = False,
    ocr_used: bool = False,
) -> uuid.UUID:
    rid = uuid.uuid4()
    with _connect() as conn:
        _ensure_schema(conn)
        conn.execute(
            """
            INSERT INTO resumes
                (id, filename, raw_markdown, sections, search_text, job_scope,
                 profile, requires_extraction, ocr_used)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
            """,
            (rid, filename, raw_markdown, Jsonb(sections), search_text, job_scope,
             Jsonb(profile) if profile is not None else None,
             requires_extraction, ocr_used),
        )
    return rid


def update_resume_extraction(resume_id: uuid.UUID, profile: dict, search_text: str) -> None:
    with _connect() as conn:
        _ensure_schema(conn)
        conn.execute(
            """
            UPDATE resumes SET profile = %s, search_text = %s, requires_extraction = false
            WHERE id = %s
            """,
            (Jsonb(profile), search_text, resume_id),
        )


def resumes_requiring_extraction(limit: int = 50) -> list[tuple[uuid.UUID, str]]:
    # ponytail: limit caps one retry batch; call the endpoint again for the rest
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            "SELECT id, raw_markdown FROM resumes WHERE requires_extraction ORDER BY uploaded_at LIMIT %s",
            (limit,),
        ).fetchall()
    return [(r[0], r[1]) for r in rows]


def get_resume(resume_id: uuid.UUID) -> dict | None:
    with _connect() as conn:
        _ensure_schema(conn)
        row = conn.execute(
            """
            SELECT id, filename, uploaded_at, sections, status,
                   job_scope, profile, requires_extraction, ocr_used
            FROM resumes WHERE id = %s
            """,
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
        "job_scope": row[5],
        "profile": row[6],
        "requires_extraction": row[7],
        "ocr_used": row[8],
    }


def get_resume_raw(resume_id: uuid.UUID) -> str | None:
    with _connect() as conn:
        _ensure_schema(conn)
        row = conn.execute(
            "SELECT raw_markdown FROM resumes WHERE id = %s", (resume_id,)
        ).fetchone()
    return row[0] if row else None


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


def _filters(job_scope: str | None, min_years: float | None, col: str = "") -> tuple[str, list]:
    # ponytail: the "IS NULL OR ... >= %s" phrasing from the spec trips ParadeDB's
    # bm25 custom scan ("Unsupported query shape") once @@@ has actual matching
    # rows — confirmed via psql, independent of psycopg. COALESCE(..., %s) >= %s
    # is logically identical (NULL coalesces to the threshold itself, so it always
    # passes) and produces a query shape ParadeDB's planner accepts.
    sql, params = "", []
    if job_scope is not None:
        sql += f" AND {col}job_scope IN (%s, 'all')"
        params.append(job_scope)
    if min_years is not None:
        sql += f" AND COALESCE(({col}profile->>'total_years_experience')::float, %s) >= %s"
        params.append(min_years)
        params.append(min_years)
    return sql, params


def bm25_search(
    query: str, limit: int = 200,
    job_scope: str | None = None, min_years: float | None = None,
) -> list[tuple[uuid.UUID, float]]:
    fsql, fparams = _filters(job_scope, min_years)
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            f"""
            SELECT id, paradedb.score(id) AS score FROM resumes
            WHERE search_text @@@ %s{fsql}
            ORDER BY score DESC LIMIT %s
            """,
            [query, *fparams, limit],
        ).fetchall()
    return [(r[0], r[1]) for r in rows]


def vector_search(
    qvec: list[float], model: str, limit: int = 200,
    job_scope: str | None = None, min_years: float | None = None,
) -> list[tuple[uuid.UUID, float]]:
    fsql, fparams = _filters(job_scope, min_years, col="r.")
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            f"""
            SELECT e.resume_id, MIN(e.embedding <=> %s::vector) AS dist
            FROM resume_embeddings e JOIN resumes r ON r.id = e.resume_id
            WHERE e.model = %s{fsql}
            GROUP BY e.resume_id ORDER BY dist ASC LIMIT %s
            """,
            [_vec_literal(qvec), model, *fparams, limit],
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


def get_filenames(ids: list[uuid.UUID]) -> dict[uuid.UUID, str]:
    if not ids:
        return {}
    with _connect() as conn:
        _ensure_schema(conn)
        rows = conn.execute(
            "SELECT id, filename FROM resumes WHERE id = ANY(%s)", (ids,)
        ).fetchall()
    return {r[0]: r[1] for r in rows}
