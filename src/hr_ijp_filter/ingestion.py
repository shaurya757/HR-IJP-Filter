import io
import re
import zipfile
from collections import Counter

import pymupdf
from markitdown import MarkItDown, StreamInfo


class IngestionError(Exception):
    pass


# OCR strategy: full-page Tesseract (installed in the Docker image) on pages
# with no selectable text. Tesseract runs in-process, per page, stateless —
# there is no instance to launch, pool, or keep warm. If we ever switch to an
# onnx engine (RapidOCR/PaddleOCR), load its model ONCE here at module level,
# mirroring _MARKITDOWN below.
_MARKITDOWN = MarkItDown(enable_plugins=False)  # built once, reused every call

_IMAGE_TAG = re.compile(r"!\[[^\]]*\]\([^)]*\)")
_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_HYPHEN_BREAK = re.compile(r"(\w)-\n(\w)")
_PAGE_NUMBER = re.compile(
    r"^\s*(page\s+\d+(\s*(of|/)\s*\d+)?|\d+\s*(of|/)\s*\d+|\d{1,2})\s*$",
    re.IGNORECASE,
)
_BULLET = re.compile(r"^[ \t]*[•·▪◦*][ \t]+", re.MULTILINE)
_STRIKETHROUGH = re.compile(r"~~(.*?)~~")
_INLINE_GLYPH_BULLET = re.compile(r"\s+[¢]«?[ \t]*|\s+e«[ \t]*")  # OCR misreads of PDF bullets
_OCR_E_BULLET = re.compile(r"^[ \t]*e«?[ \t]+(?=[A-Za-z0-9])", re.MULTILINE)  # line-start 'e' bullet
_EMPTY_HEADING = re.compile(r"^#{1,6}\s*$")

_OCR_DPI = 300  # 150 loses bottom-of-page text on dense resumes; 300 and 400 test identical
MIN_RESUME_CHARS = 200  # ponytail: below this it's junk, not a resume; raise if a legit micro-CV ever appears


def preprocess(md: str) -> str:
    md = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", "", md)  # keep \n and \t; postgres rejects NUL
    md = md.replace("\r\n", "\n").replace(" ", " ")  # nbsp -> space
    md = _IMAGE_TAG.sub("", md)
    md = _LINK.sub(r"\1", md)
    md = _HYPHEN_BREAK.sub(r"\1\2", md)
    md = _STRIKETHROUGH.sub(r"\1", md)  # pymupdf wraps misrendered glyphs in ~~..~~; keep content
    md = _INLINE_GLYPH_BULLET.sub("\n- ", md)
    md = _OCR_E_BULLET.sub("- ", md)
    lines = [line.rstrip() for line in md.split("\n")]
    lines = [line for line in lines if not _PAGE_NUMBER.match(line) and not _EMPTY_HEADING.match(line)]
    # running headers/footers: short non-heading, non-bullet lines repeated 3+ times
    counts = Counter(
        line for line in lines
        if 0 < len(line) <= 60 and not line.startswith(("#", "-", "*"))
    )
    repeated = {line for line, n in counts.items() if n >= 3}
    lines = [line for line in lines if line not in repeated]
    md = "\n".join(lines)
    md = _BULLET.sub("- ", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip()


def _ocr_page(page: "pymupdf.Page") -> str:
    """Whole-page OCR at fixed DPI — always the full page, never regions.
    Deterministic, unlike pymupdf4llm's internal OCR (no DPI control, observed
    truncating dense pages), which must never be used as the OCR path."""
    return page.get_text(textpage=page.get_textpage_ocr(dpi=_OCR_DPI, full=True))


def _pdf_to_markdown(data: bytes) -> tuple[str, bool]:
    """Per-page routing with two deterministic primitives, no layout ML:
    pages with a text layer extract via raw get_text(sort=True); textless pages
    (scanned, or text drawn as vector outlines) get full-page Tesseract.
    pymupdf4llm was removed after it dropped content on text pages and
    truncated dense OCR pages — do not reintroduce it."""
    ocr_used = False
    try:
        with pymupdf.open(stream=data, filetype="pdf") as doc:
            parts = []
            for page in doc:
                text = page.get_text(sort=True).strip()
                if text:
                    parts.append(text)
                    continue
                try:
                    parts.append(_ocr_page(page))
                    ocr_used = True
                except RuntimeError:
                    continue  # no OCR engine locally: keep the pages we have
            return "\n\n".join(parts), ocr_used
    except Exception as e:
        raise IngestionError(f"could not parse PDF ({e.__class__.__name__})") from e


_DOCX_REL = re.compile(rb"<Relationship\b[^>]*?/>")
# 1x1 transparent PNG used to replace externally-linked images (tracking pixels)
_DUMMY_PNG = bytes.fromhex(
    "89504e470d0a1a0a0000000d49484452000000010000000108060000001f15c489"
    "0000000d4944415478da63fcffffff3f0300050001010027dd8f0000000049454e44ae426082"
)


def _strip_external_images(data: bytes) -> bytes:
    """Job-portal DOCX exports (Naukri et al.) embed tracking pixels as images with an
    external http Target; mammoth (markitdown's engine) only loads images from inside
    the archive and dies with KeyError. Redirect such rels to an embedded dummy PNG.
    Returns the original bytes untouched when nothing needs patching."""
    try:
        src = zipfile.ZipFile(io.BytesIO(data))
        out_buf = io.BytesIO()
        patched = False
        with zipfile.ZipFile(out_buf, "w", zipfile.ZIP_DEFLATED) as out:
            for item in src.infolist():
                content = src.read(item.filename)
                if item.filename.endswith(".rels"):
                    def _sub(m: "re.Match[bytes]") -> bytes:
                        nonlocal patched
                        rel = m.group(0)
                        if b'/image"' in rel and b'Target="http' in rel:
                            patched = True
                            rel = re.sub(rb'Target="[^"]*"', b'Target="media/stripped_external.png"', rel)
                            rel = re.sub(rb'\s*TargetMode="[^"]*"', b"", rel)
                        return rel

                    content = _DOCX_REL.sub(_sub, content)
                out.writestr(item, content)
            if patched:
                out.writestr("word/media/stripped_external.png", _DUMMY_PNG)
        return out_buf.getvalue() if patched else data
    except Exception:
        return data  # malformed zip etc. — let the converter produce the real error


def _docx_to_markdown(data: bytes) -> str:
    if not data.startswith(b"PK"):
        raise IngestionError("could not parse DOCX (not a valid .docx file)")
    try:
        result = _MARKITDOWN.convert_stream(
            io.BytesIO(_strip_external_images(data)), stream_info=StreamInfo(extension=".docx")
        )
        return result.text_content
    except Exception as e:
        raise IngestionError(f"could not parse DOCX ({e.__class__.__name__})") from e


def to_markdown(filename: str, data: bytes) -> tuple[str, bool]:
    """Returns (markdown, ocr_used). ocr_used=True iff any PDF page needed Tesseract."""
    name = filename.lower()
    ocr_used = False
    if name.endswith(".pdf"):
        md, ocr_used = _pdf_to_markdown(data)
    elif name.endswith(".docx"):
        md = _docx_to_markdown(data)
    else:
        raise IngestionError("unsupported file type (need .pdf or .docx)")
    md = preprocess(md)
    if not md:
        raise IngestionError("no extractable text (scanned without OCR engine, or empty document)")
    if len(md) < MIN_RESUME_CHARS:
        # guards LLM hallucination: sent a near-empty input, the model invents a full
        # candidate profile. A real resume is never this short; fail loudly instead.
        raise IngestionError(
            f"extracted only {len(md)} characters — too little content for a resume"
        )
    return md, ocr_used
