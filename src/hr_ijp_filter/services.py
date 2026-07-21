import json
import os

from openai import OpenAI

from src.hr_ijp_filter.models import JobProfile, ResumeProfile

EXTRACTION_PROMPT = """You extract structured hiring requirements from job postings (technical and non-technical).
do not add buzz words keep it strictly objective

From the job posting, produce:
- must_have: keywords the posting requires (skills, tools, competencies).
- nice_to_have: keywords the posting prefers or lists as a bonus.
- For EVERY keyword, fill aliases with common abbreviations, synonyms, and resume lingo a candidate might write instead (e.g. "kubernetes" -> ["k8s"], "machine learning" -> ["ML"], "human resources operations" -> ["people ops", "HR ops"]). Use an empty list only when no common variant exists.
- min_years_experience: minimum years of overall experience required, or null if not stated.
- education: required degrees or qualifications, empty list if none.
- certifications: required or preferred certifications, empty list if none.
- summary: a 2-4 sentence digest of the role: seniority, domain, and the core work. No benefits or company boilerplate.

Extract only what the posting asks of candidates. Ignore company boilerplate, benefits, and EEO statements. Keep keywords short (1-4 words) and lowercase.

Return a single JSON object in EXACTLY this shape (every keyword is an object with "keyword" and "aliases"):
{"must_have": [{"keyword": "kubernetes", "aliases": ["k8s"]}], "nice_to_have": [{"keyword": "terraform", "aliases": []}], "min_years_experience": 5, "education": ["B.Tech"], "certifications": [], "summary": "2-4 sentence role digest."}
Use null for min_years_experience when the posting does not state it."""

RESUME_EXTRACTION_PROMPT = """You extract structured candidate data from a resume (markdown or plain text). Be strictly factual — never invent skills, employers, or numbers not present in the resume. Be concise; no filler.

Produce:
- skills: every technical and professional skill the candidate demonstrably has, each as its canonical lowercase form ("postgresql", not "Postgres DB"; "kubernetes", not "k8s"). Short (1-4 words), no duplicates, no aliases.
- total_years_experience: total professional experience in years (internships count, estimate from dates; decimals fine), or null if undeterminable.
- companies: employers the candidate actually worked for (not project clients or colleges).
- titles: job titles held.
- education: one string per degree ("B.E. Computer Engineering, Thapar Institute").
- certifications: formal certifications only, empty list if none.
- summary: recruiter-style narrative of who this candidate is, their strongest areas, their key responsibilities and measurable achievements. Maximum 150 words."""


class ExtractionError(Exception):
    pass


class ConfigurationError(Exception):
    pass


def _client() -> OpenAI:
    api_key = os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        raise ConfigurationError("OPENROUTER_API_KEY is not set")
    return OpenAI(
        base_url=os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
        api_key=api_key,
        timeout=60.0,  # ponytail: flat 60s timeout, tune per-model if needed
    )


def _resume_client() -> OpenAI:
    """Client for resume extraction. TODO(handover): the client will provide a
    self-hosted OpenAI-compatible server — set RESUME_LLM_BASE_URL=http://<ip>/v1
    (+ RESUME_LLM_API_KEY if it needs one, RESUME_LLM_MODEL for the served model).
    Until then this falls back to the OpenRouter client."""
    base_url = os.environ.get("RESUME_LLM_BASE_URL")
    if not base_url:
        return _client()  # OpenRouter fallback until the extraction server exists
    return OpenAI(
        base_url=base_url,
        api_key=os.environ.get("RESUME_LLM_API_KEY") or "unused",  # self-hosted servers often need none
        # long OCR'd resumes can exceed 60s on a busy self-hosted 8B; tune per deployment
        timeout=float(os.environ.get("RESUME_LLM_TIMEOUT") or 60),
    )


def _resume_model() -> str:
    return (
        os.environ.get("RESUME_LLM_MODEL")
        or os.environ.get("OPENROUTER_MODEL")
        or "nvidia/nemotron-3-super-120b-a12b:free"
    )


def _parse_structured(system_prompt: str, user_content: str, response_format, client: OpenAI | None, model: str | None = None):
    if client is None:
        client = _client()
    # ponytail: free-tier default, slower (~19s) and can rate-limit; set OPENROUTER_MODEL to a paid model if that bites
    if model is None:
        model = os.environ.get("OPENROUTER_MODEL") or "nvidia/nemotron-3-super-120b-a12b:free"
    last_err: Exception | None = None
    for _ in range(2):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                max_tokens=16384,
                response_format={"type": "json_object"},
            )
        except Exception as e:
            last_err = e
            continue
        if not resp.choices:
            last_err = ExtractionError("model returned no choices")
            continue
        text = resp.choices[0].message.content
        if text is None:
            last_err = ExtractionError(resp.choices[0].message.refusal or "model returned no content")
            continue
        try:
            return response_format.model_validate_json(text)
        except Exception as e:
            last_err = e
            continue
    raise ExtractionError(f"extraction failed after retry: {last_err}") from last_err


def extract_job_profile(job_description: str, client: OpenAI | None = None) -> JobProfile:
    return _parse_structured(EXTRACTION_PROMPT, job_description, JobProfile, client)


def extract_resume_profile(resume_markdown: str, client: OpenAI | None = None) -> ResumeProfile:
    if client is None:
        client = _resume_client()
    return _parse_structured(RESUME_EXTRACTION_PROMPT, resume_markdown, ResumeProfile, client, model=_resume_model())


def profile_is_usable(profile: ResumeProfile) -> bool:
    """Validation gate: 'properly extracted' = at least one skill or a real summary."""
    return bool(profile.skills) or bool(profile.summary.strip())
