from types import SimpleNamespace

import pytest

from src.hr_ijp_filter.models import JobProfile, Keyword, ResumeProfile
from src.hr_ijp_filter.services import ExtractionError, extract_job_profile, extract_resume_profile, profile_is_usable

PROFILE = JobProfile(
    must_have=[Keyword(keyword="python", aliases=[])],
    nice_to_have=[Keyword(keyword="kubernetes", aliases=["k8s"])],
    min_years_experience=3,
    education=["B.Tech"],
    certifications=[],
)


class _FakeCreate:
    """Mimics client.chat.completions.create: services now parses message.content
    JSON itself (json_object mode) instead of using the SDK's .parse helper."""

    def __init__(self, outcomes):
        # each outcome: a model instance (-> its JSON), a raw string, an Exception, or None (empty choices)
        self._outcomes = list(outcomes)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        outcome = self._outcomes.pop(0) if len(self._outcomes) > 1 else self._outcomes[0]
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is None:
            return SimpleNamespace(choices=[])
        content = outcome if isinstance(outcome, str) else outcome.model_dump_json()
        msg = SimpleNamespace(content=content, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _fake_client(*outcomes):
    fake = _FakeCreate(outcomes)
    return SimpleNamespace(chat=SimpleNamespace(completions=fake)), fake


def test_returns_parsed_profile():
    client, fake = _fake_client(PROFILE)
    result = extract_job_profile("need a python dev", client=client)
    assert result == PROFILE
    assert len(fake.calls) == 1


def test_retries_once_then_succeeds():
    client, fake = _fake_client(ValueError("boom"), PROFILE)
    result = extract_job_profile("need a python dev", client=client)
    assert result == PROFILE
    assert len(fake.calls) == 2


def test_raises_extraction_error_after_retry_exhausted():
    client, fake = _fake_client(ValueError("boom"))
    with pytest.raises(ExtractionError):
        extract_job_profile("need a python dev", client=client)
    assert len(fake.calls) == 2


def test_invalid_json_content_counts_as_failure():
    client, fake = _fake_client("not json at all")
    with pytest.raises(ExtractionError):
        extract_job_profile("need a python dev", client=client)
    assert len(fake.calls) == 2


def test_empty_choices_counts_as_failure():
    client, fake = _fake_client(None)
    with pytest.raises(ExtractionError):
        extract_job_profile("need a python dev", client=client)
    assert len(fake.calls) == 2


# Resume extraction tests

_GOOD_PROFILE = ResumeProfile(
    skills=["python"],
    total_years_experience=2.0,
    companies=[],
    titles=[],
    education=[],
    certifications=[],
    summary="Engineer.",
)

_EMPTY_PROFILE = ResumeProfile(
    skills=[],
    total_years_experience=None,
    companies=[],
    titles=[],
    education=[],
    certifications=[],
    summary="",
)


def test_extract_resume_profile_returns_parsed():
    client, fake = _fake_client(_GOOD_PROFILE)
    out = extract_resume_profile("# Resume\nPython dev", client=client)
    assert out.skills == ["python"]
    assert fake.calls[0]["response_format"] == {"type": "json_object"}


def test_profile_is_usable_gate():
    assert profile_is_usable(_GOOD_PROFILE) is True
    assert profile_is_usable(_EMPTY_PROFILE) is False
    summary_only = _EMPTY_PROFILE.model_copy(update={"summary": "Solid candidate."})
    assert profile_is_usable(summary_only) is True


def test_resume_extraction_uses_dedicated_model_env(monkeypatch):
    monkeypatch.setenv("RESUME_LLM_MODEL", "my-local-model")
    client, fake = _fake_client(_GOOD_PROFILE)
    extract_resume_profile("# Resume", client=client)
    assert fake.calls[0]["model"] == "my-local-model"


def test_resume_extraction_model_falls_back_to_openrouter(monkeypatch):
    monkeypatch.delenv("RESUME_LLM_MODEL", raising=False)
    monkeypatch.setenv("OPENROUTER_MODEL", "some-openrouter-model")
    client, fake = _fake_client(_GOOD_PROFILE)
    extract_resume_profile("# Resume", client=client)
    assert fake.calls[0]["model"] == "some-openrouter-model"
