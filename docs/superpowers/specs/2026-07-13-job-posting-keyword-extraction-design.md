# Job Posting Keyword Extraction — Design

**Date:** 2026-07-13
**Status:** Approved

## Goal

Replace the frequency-based `extract_key_words` (returns filler like "experience", "team") with an LLM-based extractor that returns a structured, resume-matchable profile from a job posting — tech and non-tech alike. Resume-side matching stays rule-based and is **out of scope** for this build; a later scoring stage will add an LLM there.

## Approach

Single LLM call per posting via OpenRouter (OpenAI-compatible API), output forced into a JSON schema derived from a Pydantic model. The LLM generates alias/lingo variants per keyword ("k8s" → "kubernetes", "people ops" → "HR operations") so the downstream rule-based resume matcher can catch wording variations.

Rejected alternatives: spaCy noun-phrase extraction + LLM cleanup (two moving parts, heavyweight dep, worse output); LLM keywords + hand-maintained synonym dictionary (endless curation across job families).

## Components

### `models.py`

```python
class Keyword(BaseModel):
    keyword: str
    aliases: list[str]

class JobProfile(BaseModel):
    must_have: list[Keyword]
    nice_to_have: list[Keyword]
    min_years_experience: int | None
    education: list[str]
    certifications: list[str]
```

Existing `jobDescription` request model unchanged.

### `services.py`

- Delete `extract_key_words` and `STOP_WORDS`. No rule-based fallback — a fallback silently returning garbage keywords is worse than a clear error.
- Add `extract_job_profile(text: str) -> JobProfile`:
  - One chat completion via the `openai` SDK pointed at OpenRouter.
  - `response_format` JSON schema generated from `JobProfile.model_json_schema()`.
  - Prompt instructs: extract must-have vs nice-to-have keywords, include common abbreviations/synonyms/lingo variants as aliases, capture experience/education/certification requirements.
  - One retry on JSON/validation failure, then raise.

### `routes.py`

`POST /jobDescription` returns the `JobProfile` JSON. LLM failure after retry → HTTP 502.

### Config (env vars)

| Var | Default | Purpose |
|---|---|---|
| `OPENROUTER_API_KEY` | — (required) | Auth |
| `OPENROUTER_MODEL` | `openai/gpt-4o-mini` | Model selection (any structured-output-capable model works) |
| `OPENROUTER_BASE_URL` | `https://openrouter.ai/api/v1` | Migration to company-hosted LLM later = change this + model, zero code changes |

### Dependencies

Add `openai` (SDK only; OpenRouter is API-compatible). No other new deps.

## Error handling

- Missing API key → clear startup/first-call error.
- LLM returns invalid JSON / fails schema validation → one retry → 502 with a plain error message.

## Testing

- `test_services.py`: profile parsing/validation with a mocked LLM response, and the retry-then-raise path.
- One runnable live check (script or marked test) against a sample posting for manual verification.

## Explicitly skipped

- Rule-based fallback extractor (deleted, see above)
- Response caching — add only if identical postings get re-submitted
- Batch endpoints
- Resume matching endpoint — next build, once real extraction output is visible
