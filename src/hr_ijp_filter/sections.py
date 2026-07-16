import re

OBJECTIVE_KEYS = ("skills", "experience", "education", "certifications")
FUZZY_KEYS = ("summary", "responsibilities", "achievements", "header")

_SYNONYMS = {
    "skills": {"skills", "technical skills", "core competencies", "key skills",
               "technologies", "tech stack"},
    "experience": {"experience", "work experience", "professional experience",
                   "employment history", "work history", "career history"},
    "education": {"education", "academic background", "qualifications", "academics"},
    "certifications": {"certifications", "certificates", "licenses", "courses"},
    "summary": {"summary", "professional summary", "objective", "career objective",
                "profile", "about", "about me"},
    "responsibilities": {"responsibilities", "roles and responsibilities"},
    "achievements": {"achievements", "accomplishments", "awards", "honors"},
}
_LOOKUP = {syn: key for key, syns in _SYNONYMS.items() for syn in syns}

_MD_HEADING = re.compile(r"^#{1,4}\s+(.+)$")
_BOLD_LINE = re.compile(r"^\*\*(.+?)\*\*:?\s*$")


_EDGE_PUNCT = " \t\"'‘’“”`.,;:|-"  # OCR often glues quotes/punctuation onto headings


def _heading_key(line: str) -> str | None:
    stripped = line.strip()
    m = _MD_HEADING.match(stripped) or _BOLD_LINE.match(stripped)
    text = (m.group(1) if m else stripped).strip(_EDGE_PUNCT).lower()
    # ponytail: exact synonym match only; fuzzy heading matching if real resumes miss too often
    return _LOOKUP.get(text)


_LINE_PREFIX = re.compile(r"^(?:[-*•]\s+|#{1,6}\s+)")


def _leading_key(line: str) -> tuple[str, str] | None:
    """Match an ALL-CAPS section keyword at the start of a line with content after it.

    Handles PDF layouts where pymupdf4llm merges the heading into the first
    content line, e.g. "- EDUCATION Ahlcon Public School Delhi ...".
    """
    s = _LINE_PREFIX.sub("", line.strip())
    words = s.split()
    for n in (3, 2, 1):  # longest synonym is 3 words
        if len(words) > n:
            prefix = " ".join(words[:n]).strip(_EDGE_PUNCT)
            key = _LOOKUP.get(prefix.lower())
            if key and prefix.isupper():  # caps required: "My education started" is prose
                return key, " ".join(words[n:])
    return None


def split_sections(md: str) -> dict[str, str]:
    """Markdown in, canonical sections out. Values stay markdown; no text is dropped."""
    sections: dict[str, list[str]] = {}
    current = "header"
    for line in md.split("\n"):
        key = _heading_key(line)
        if key:
            current = key
            sections.setdefault(current, [])
            continue
        leading = _leading_key(line)
        if leading:
            current, remainder = leading
            sections.setdefault(current, []).append(remainder)
        else:
            sections.setdefault(current, []).append(line)
    return {k: "\n".join(v).strip() for k, v in sections.items() if "\n".join(v).strip()}
