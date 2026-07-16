from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from src.hr_ijp_filter.models import JobProfile, Keyword, ResumeProfile, ResumeSkill
from src.hr_ijp_filter.services import ExtractionError, extract_job_profile, extract_resume_profile, profile_is_usable

PROFILE = JobProfile(
    must_have=[Keyword(keyword="python", aliases=[])],
    nice_to_have=[Keyword(keyword="kubernetes", aliases=["k8s"])],
    min_years_experience=3,
    education=["B.Tech"],
    certifications=[],
)


def make_response(parsed, refusal=None):
    resp = MagicMock()
    resp.choices = [MagicMock(message=MagicMock(parsed=parsed, refusal=refusal))]
    return resp


def test_returns_parsed_profile():
    client = MagicMock()
    client.chat.completions.parse.return_value = make_response(PROFILE)
    result = extract_job_profile("need a python dev", client=client)
    assert result == PROFILE
    assert client.chat.completions.parse.call_count == 1


def test_retries_once_then_succeeds():
    client = MagicMock()
    client.chat.completions.parse.side_effect = [
        ValueError("invalid json"),
        make_response(PROFILE),
    ]
    result = extract_job_profile("need a python dev", client=client)
    assert result == PROFILE
    assert client.chat.completions.parse.call_count == 2


def test_raises_extraction_error_after_retry_exhausted():
    client = MagicMock()
    client.chat.completions.parse.side_effect = ValueError("invalid json")
    with pytest.raises(ExtractionError):
        extract_job_profile("need a python dev", client=client)
    assert client.chat.completions.parse.call_count == 2


def test_refusal_counts_as_failure():
    client = MagicMock()
    client.chat.completions.parse.return_value = make_response(None, refusal="I cannot do that")
    with pytest.raises(ExtractionError, match="I cannot do that"):
        extract_job_profile("need a python dev", client=client)


def test_empty_choices_counts_as_failure():
    client = MagicMock()
    resp = MagicMock()
    resp.choices = []
    client.chat.completions.parse.return_value = resp
    with pytest.raises(ExtractionError):
        extract_job_profile("need a python dev", client=client)
    assert client.chat.completions.parse.call_count == 2


# Resume extraction tests

_GOOD_PROFILE = ResumeProfile(
    skills=[ResumeSkill(name="python", aliases=["py"])],
    total_years_experience=2.0,
    companies=[],
    titles=[],
    education=[],
    certifications=[],
    summary="Engineer.",
    responsibilities=[],
    achievements=[],
)

_EMPTY_PROFILE = ResumeProfile(
    skills=[],
    total_years_experience=None,
    companies=[],
    titles=[],
    education=[],
    certifications=[],
    summary="",
    responsibilities=[],
    achievements=[],
)


class _FakeParse:
    def __init__(self, parsed):
        self._parsed = parsed
        self.calls = []

    def parse(self, **kwargs):
        self.calls.append(kwargs)
        msg = SimpleNamespace(parsed=self._parsed, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def _fake_client(parsed):
    fake = _FakeParse(parsed)
    return SimpleNamespace(chat=SimpleNamespace(completions=fake)), fake


def test_extract_resume_profile_returns_parsed():
    client, fake = _fake_client(_GOOD_PROFILE)
    out = extract_resume_profile("# Resume\nPython dev", client=client)
    assert out.skills[0].name == "python"
    assert fake.calls[0]["response_format"] is ResumeProfile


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
