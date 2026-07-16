import logging
import uuid

import psycopg
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from openai import OpenAIError
from psycopg import OperationalError
from starlette.concurrency import run_in_threadpool

from src.hr_ijp_filter.db import (
    get_resume,
    insert_embeddings,
    insert_resume,
    resumes_requiring_extraction,
    update_resume_extraction,
)
from src.hr_ijp_filter.embeddings import DIMS, MODEL_NAME, embed
from src.hr_ijp_filter.ingestion import IngestionError, to_markdown
from src.hr_ijp_filter.matching import match as run_match
from src.hr_ijp_filter.matching import profile_search_text, raw_search_text
from src.hr_ijp_filter.models import (
    JOB_SCOPES,
    JobProfile,
    MatchRequest,
    MatchResponse,
    ResumeProfile,
    ResumeUploadResponse,
    ResumeUploadResult,
    RetryExtractionResponse,
    jobDescription,
)
from src.hr_ijp_filter.sections import split_sections
from src.hr_ijp_filter.services import (
    ConfigurationError,
    ExtractionError,
    extract_job_profile,
    extract_resume_profile,
    profile_is_usable,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _extract_or_http_error(text: str) -> JobProfile:
    try:
        return extract_job_profile(text)
    except ConfigurationError:
        logger.exception("job description extraction misconfigured")
        raise HTTPException(status_code=500, detail="server misconfigured")
    except (ExtractionError, OpenAIError):
        logger.exception("job description extraction failed")
        raise HTTPException(status_code=502, detail="keyword extraction failed")


@router.post("/jobDescription")
def upload_job_description(data: jobDescription) -> JobProfile:
    return _extract_or_http_error(data.job_description)


@router.post(
    "/jobDescription/text",
    openapi_extra={
        "requestBody": {
            "content": {"text/plain": {"schema": {"type": "string"}}},
            "required": True,
        }
    },
)
async def upload_job_description_text(request: Request) -> JobProfile:
    """Paste-friendly variant: raw text body, no JSON escaping needed (use this from /docs)."""
    text = (await request.body()).decode("utf-8", errors="replace").strip()
    if not 1 <= len(text) <= 20000:
        raise HTTPException(
            status_code=422, detail="body must be 1-20000 characters of plain text"
        )
    return await run_in_threadpool(_extract_or_http_error, text)


MAX_FILES = 20
MAX_FILE_BYTES = 5 * 1024 * 1024


def _embed_profile(resume_id, profile: ResumeProfile) -> None:
    texts = {
        "summary": profile.summary.strip(),
        "responsibilities": "\n".join(profile.responsibilities),
        "achievements": "\n".join(profile.achievements),
    }
    texts = {k: v for k, v in texts.items() if v}
    if not texts:
        return
    try:
        keys = list(texts)
        vectors = embed([texts[k] for k in keys])
        insert_embeddings(
            resume_id,
            [(k, MODEL_NAME, DIMS, v, texts[k]) for k, v in zip(keys, vectors)],
        )
    except Exception:
        # ponytail: embedding failure must not fail ingestion — resume stays BM25-searchable
        logger.exception("embedding failed for resume %s", resume_id)


def _ingest_one(filename: str, data: bytes, job_scope: str) -> ResumeUploadResult:
    try:
        md, ocr_used = to_markdown(filename, data)
        sections = split_sections(md)
        profile: ResumeProfile | None = None
        try:
            candidate = extract_resume_profile(md)
            if profile_is_usable(candidate):
                profile = candidate
            else:
                logger.warning("extraction gate rejected junk profile for %s", filename)
        except (ExtractionError, OpenAIError):
            # ConfigurationError deliberately NOT caught: no API key = 500, not silent degradation
            logger.exception("resume extraction failed for %s; storing degraded", filename)
        search_text = profile_search_text(profile) if profile else raw_search_text(sections)
        rid = insert_resume(
            filename, md, sections, search_text,
            job_scope=job_scope,
            profile=profile.model_dump() if profile else None,
            requires_extraction=profile is None,
            ocr_used=ocr_used,
        )
        if profile:
            _embed_profile(rid, profile)
        return ResumeUploadResult(
            filename=filename, status="ok", resume_id=str(rid),
            sections=sorted(sections), extracted=profile is not None, ocr_used=ocr_used,
        )
    except IngestionError as e:
        logger.warning("ingestion failed for %s: %s", filename, e)
        return ResumeUploadResult(filename=filename, status="failed", reason=str(e))
    except psycopg.Error:
        logger.exception("storing resume %s failed", filename)
        return ResumeUploadResult(filename=filename, status="failed", reason="storage error")


@router.post("/resumes")
async def upload_resumes(
    files: list[UploadFile] = File(...),
    job_scope: str = Form("all"),  # TODO(handover): buckets live in models.JOB_SCOPES
) -> ResumeUploadResponse:
    if job_scope not in JOB_SCOPES:
        raise HTTPException(
            status_code=422, detail=f"unknown job_scope; use one of {sorted(JOB_SCOPES)}"
        )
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
            await run_in_threadpool(_ingest_one, name, data, job_scope)
            for name, data in payloads
        ]
    except ConfigurationError:
        logger.exception("resume ingestion misconfigured")
        raise HTTPException(status_code=500, detail="server misconfigured")
    except OperationalError:
        logger.exception("database unreachable during resume ingestion")
        raise HTTPException(status_code=503, detail="database unavailable")
    return ResumeUploadResponse(results=results)


@router.post("/resumes/retry-extraction")
def retry_extraction() -> RetryExtractionResponse:
    """Re-run LLM extraction for resumes stored degraded (requires_extraction)."""
    try:
        rows = resumes_requiring_extraction()
        succeeded = 0
        for rid, raw_md in rows:
            try:
                candidate = extract_resume_profile(raw_md)
                if not profile_is_usable(candidate):
                    continue
                update_resume_extraction(rid, candidate.model_dump(), profile_search_text(candidate))
                _embed_profile(rid, candidate)
                succeeded += 1
            except (ExtractionError, OpenAIError):
                logger.exception("retry extraction failed for %s", rid)
        return RetryExtractionResponse(attempted=len(rows), succeeded=succeeded)
    except ConfigurationError:
        logger.exception("retry extraction misconfigured")
        raise HTTPException(status_code=500, detail="server misconfigured")
    except OperationalError:
        logger.exception("database unreachable during retry extraction")
        raise HTTPException(status_code=503, detail="database unavailable")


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


@router.post("/match")
def match_resumes(req: MatchRequest) -> MatchResponse:
    if bool(req.job_description) == bool(req.job_profile):
        raise HTTPException(
            status_code=422, detail="provide exactly one of job_description or job_profile"
        )
    if req.job_scope is not None and req.job_scope not in JOB_SCOPES:
        raise HTTPException(
            status_code=422, detail=f"unknown job_scope; use one of {sorted(JOB_SCOPES)}"
        )
    try:
        profile = req.job_profile or extract_job_profile(req.job_description)
        results = run_match(
            profile, top_k=req.top_k, query_text=req.job_description, job_scope=req.job_scope
        )
        return MatchResponse(results=results)
    except ConfigurationError:
        logger.exception("match misconfigured")
        raise HTTPException(status_code=500, detail="server misconfigured")
    except (ExtractionError, OpenAIError):
        logger.exception("profile extraction failed during match")
        raise HTTPException(status_code=502, detail="keyword extraction failed")
    except OperationalError:
        logger.exception("database unreachable during match")
        raise HTTPException(status_code=503, detail="database unavailable")
