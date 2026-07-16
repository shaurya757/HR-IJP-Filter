from src.hr_ijp_filter.sections import FUZZY_KEYS, OBJECTIVE_KEYS, split_sections


def test_markdown_headings_split_into_canonical_keys():
    md = (
        "# Jane Doe\njane@corp.com | Bengaluru\n\n"
        "## Professional Summary\nHR leader with a decade of experience.\n\n"
        "## Work Experience\nHRBP at Acme Corp (2018-2024).\n\n"
        "## Education\nMBA in HR, 2016.\n\n"
        "## Technical Skills\nWorkday, Excel."
    )
    s = split_sections(md)
    assert "jane@corp.com" in s["header"]
    assert "decade of experience" in s["summary"]
    assert "Acme Corp" in s["experience"]
    assert "MBA" in s["education"]
    assert "Workday" in s["skills"]


def test_bold_and_plain_headings_match_synonyms():
    md = (
        "**Objective:**\nGrow into a people-ops leadership role.\n\n"
        "CERTIFICATIONS\nSHRM-CP, 2022.\n\n"
        "Accomplishments\nEmployee of the year."
    )
    s = split_sections(md)
    assert "people-ops" in s["summary"]
    assert "SHRM-CP" in s["certifications"]
    assert "Employee of the year" in s["achievements"]


def test_unknown_headings_fold_into_current_section():
    md = "## Work Experience\nAcme Corp.\n\n## Volunteering\nTaught weekend classes."
    s = split_sections(md)
    assert "Volunteering" not in s  # not a canonical key
    assert "Taught weekend classes" in s["experience"]


def test_repeated_headings_concatenate():
    md = "## Skills\nPython.\n\n## Technologies\nDocker."
    s = split_sections(md)
    assert "Python" in s["skills"] and "Docker" in s["skills"]


def test_empty_sections_omitted_and_no_header_when_heading_first():
    s = split_sections("## Skills\nExcel.")
    assert "header" not in s
    assert list(s) == ["skills"]


def test_key_constants_cover_spec_taxonomy():
    assert set(OBJECTIVE_KEYS) == {"skills", "experience", "education", "certifications"}
    assert set(FUZZY_KEYS) == {"summary", "responsibilities", "achievements", "header"}


def test_caps_keyword_at_line_start_opens_section_and_keeps_remainder():
    md = (
        "Jane Doe | jane@corp.com\n"
        "- EDUCATION Ahlcon Public School Delhi CBSE board Aug. 2020\n"
        "- EXPERIENCE Data Analyst Intern June 2025 Mogliz Noida\n"
        "more experience lines\n"
    )
    s = split_sections(md)
    assert "jane@corp.com" in s["header"]
    assert "Ahlcon Public School" in s["education"]
    assert "EDUCATION" not in s["education"]
    assert "Data Analyst Intern" in s["experience"]
    assert "more experience lines" in s["experience"]


def test_multiword_caps_keyword_at_line_start():
    s = split_sections("intro\nWORK EXPERIENCE HRBP at Acme Corp 2020\n")
    assert "HRBP at Acme Corp" in s["experience"]


def test_titlecase_keyword_at_line_start_is_not_a_heading():
    s = split_sections("My education started early in life.\nSkills matter to me.\n")
    assert list(s) == ["header"]


def test_heading_with_stray_ocr_punctuation_matches():
    md = "intro\n‘TECHNICAL SKILLS\nPython, SQL\n\n“EDUCATION:”\nMBA 2016\n"
    s = split_sections(md)
    assert "Python, SQL" in s["skills"]
    assert "MBA 2016" in s["education"]
