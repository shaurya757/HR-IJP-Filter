from pydantic import BaseModel, Field

# TODO(handover): scope buckets will be defined by the client — edit this set only.
JOB_SCOPES = {"all", "software", "marketing", "finance", "hr", "sales", "operations"}


class jobDescription(BaseModel):
    job_description: str = Field(min_length=1, max_length=20000)


class Keyword(BaseModel):
    keyword: str
    aliases: list[str]


class ResumeProfile(BaseModel):
    # ponytail: lean contract — no per-skill aliases (JD-side aliases cover variant
    # matching) and no responsibilities/achievements lists (folded into summary).
    # Cuts LLM output ~4x; restore fields only if match quality measurably drops.
    skills: list[str]                    # canonical lowercase — "postgresql"
    total_years_experience: float | None
    companies: list[str]
    titles: list[str]
    education: list[str]
    certifications: list[str]
    summary: str                         # <=150 words, includes key responsibilities/achievements (embedded)


class JobProfile(BaseModel):
    must_have: list[Keyword]
    nice_to_have: list[Keyword]
    min_years_experience: int | None
    education: list[str]
    certifications: list[str]
    summary: str = ""  # LLM digest of the posting; vector-leg query text


class ResumeUploadResult(BaseModel):
    filename: str
    status: str  # "ok" | "failed"
    resume_id: str | None = None
    sections: list[str] | None = None
    reason: str | None = None
    extracted: bool | None = None  # LLM profile stored? None on failed files
    ocr_used: bool | None = None   # any page went through Tesseract?


class ResumeUploadResponse(BaseModel):
    results: list[ResumeUploadResult]


class MatchResult(BaseModel):
    resume_id: str
    filename: str
    fused_score: float
    bm25_rank: int | None      # 1-based; None = not in this leg's top-200
    vector_rank: int | None
    matched_keywords: list[str]


class MatchRequest(BaseModel):
    job_description: str | None = None
    job_profile: JobProfile | None = None
    top_k: int = Field(20, ge=1, le=100)
    job_scope: str | None = None  # None = no scope filter


class MatchResponse(BaseModel):
    results: list[MatchResult]


class RetryExtractionResponse(BaseModel):
    attempted: int
    succeeded: int
