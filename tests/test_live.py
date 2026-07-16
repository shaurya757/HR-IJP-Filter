"""Live check against OpenRouter. Runs only when OPENROUTER_API_KEY is set:

    uv run --env-file .env pytest tests/test_live.py -v -s
"""

import os

import pytest

from src.hr_ijp_filter.services import extract_job_profile

SAMPLE_POSTING = """
Senior HR Business Partner — Bengaluru

We are looking for an experienced HR Business Partner to join our People team.

Requirements:
- 5+ years of experience in human resources, with at least 2 years as an HRBP
- Strong knowledge of performance management and employee relations
- Hands-on experience with HRIS platforms (Workday preferred)
- Excellent stakeholder management and communication skills
- MBA in HR or equivalent qualification required

Nice to have:
- SHRM-CP or SHRM-SCP certification
- Experience with compensation benchmarking
"""


@pytest.mark.skipif(
    not os.environ.get("OPENROUTER_API_KEY"), reason="needs OPENROUTER_API_KEY"
)
def test_live_extraction():
    profile = extract_job_profile(SAMPLE_POSTING)
    print(profile.model_dump_json(indent=2))
    assert profile.must_have, "expected at least one must-have keyword"
    assert profile.min_years_experience == 5
