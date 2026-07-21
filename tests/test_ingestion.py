import io
import zipfile

import pymupdf
import pytest

from src.hr_ijp_filter.ingestion import IngestionError, preprocess, to_markdown

# pads synthetic fixtures past MIN_RESUME_CHARS (junk guard) without changing assertions
FILLER = "\nDelivered projects across payroll, compliance and analytics functions. " * 4


def make_pdf(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text, fontsize=11)
    data = doc.tobytes()
    doc.close()
    return data


def make_docx(paragraphs: list[str]) -> bytes:
    body = "".join(
        f"<w:p><w:r><w:t>{p}</w:t></w:r></w:p>" for p in paragraphs
    )
    document = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<w:document xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main">'
        f"<w:body>{body}</w:body></w:document>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/word/document.xml" ContentType='
        '"application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
        '2006/relationships/officeDocument" Target="word/document.xml"/>'
        "</Relationships>"
    )
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("[Content_Types].xml", content_types)
        z.writestr("_rels/.rels", rels)
        z.writestr("word/document.xml", document)
    return buf.getvalue()


def test_pdf_converts_to_markdown():
    md, _ = to_markdown("cv.pdf", make_pdf("Jane Doe\nWorkday and Excel expert." + FILLER))
    assert "Workday" in md


def test_docx_converts_to_markdown():
    md, _ = to_markdown("cv.docx", make_docx(["Jane Doe", "HRBP at Acme Corp", FILLER]))
    assert "Acme Corp" in md


def test_unsupported_extension_rejected():
    with pytest.raises(IngestionError, match="unsupported"):
        to_markdown("cv.txt", b"plain text")


def test_corrupt_pdf_rejected():
    with pytest.raises(IngestionError, match="PDF"):
        to_markdown("cv.pdf", b"not a pdf at all")


def test_empty_pdf_rejected():
    with pytest.raises(IngestionError, match="no extractable text"):
        to_markdown("cv.pdf", make_pdf(" "))


def test_preprocess_dehyphenates_and_strips_page_numbers():
    md = "manage-\nment skills\n\nPage 2 of 3\n\nreal line"
    out = preprocess(md)
    assert "management skills" in out
    assert "Page 2 of 3" not in out


def test_preprocess_normalizes_bullets_and_strips_images():
    md = "• Python\n· Docker\n![photo](data:image/png;base64,AAAA)\n[site](https://x.y)"
    out = preprocess(md)
    assert "- Python" in out and "- Docker" in out
    assert "base64" not in out
    assert "site" in out and "https://x.y" not in out


def test_preprocess_removes_repeated_headers_and_collapses_blanks():
    page = "Jane Doe - Confidential\ncontent {}\n\n\n\n"
    md = "".join(page.format(i) for i in range(3))
    out = preprocess(md)
    assert "Confidential" not in out
    assert "\n\n\n" not in out
    assert "content 0" in out and "content 2" in out


def test_corrupt_docx_rejected():
    with pytest.raises(IngestionError, match="DOCX"):
        to_markdown("cv.docx", b"not a docx at all")


def test_preprocess_keeps_bare_year_lines():
    out = preprocess("Experience\n\n2020\n\nAcme Corp")
    assert "2020" in out
    out2 = preprocess("intro\n\n3\n\nPage 2 of 3\n\npage 4\n\n7 / 12\n\nreal")
    assert "3" not in out2 and "Page 2 of 3" not in out2 and "page 4" not in out2 and "7 / 12" not in out2


def test_preprocess_strips_control_characters():
    out = preprocess("A\x00B\x01C\ntabs\tok")
    assert out == "ABC\ntabs\tok"


def test_preprocess_cleans_pymupdf_artifacts():
    md = (
        "# \n"
        "rea ~~l-~~ time systems\n"
        "Noida, Uttar Pradesh ¢ Migrated the portal ¢ Automated reporting\n"
    )
    out = preprocess(md)
    assert "#" not in out           # empty headings dropped
    assert "~~" not in out          # strikethrough wrappers unwrapped
    assert "rea l- time" in out     # content kept, not deleted
    assert "\n- Migrated the portal" in out   # ¢ glyph becomes a bullet
    assert "\n- Automated reporting" in out


def make_textless_pdf() -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.draw_line(pymupdf.Point(72, 72), pymupdf.Point(300, 300))
    data = doc.tobytes()
    doc.close()
    return data


def test_textless_pdf_routes_to_ocr(monkeypatch):
    from src.hr_ijp_filter import ingestion

    monkeypatch.setattr(
        ingestion, "_ocr_page", lambda page: "TECHNICAL SKILLS\nLanguages: Python" + FILLER
    )
    md, _ = to_markdown("cv.pdf", make_textless_pdf())
    assert "Languages: Python" in md


def test_text_layer_pdf_skips_ocr(monkeypatch):
    from src.hr_ijp_filter import ingestion

    def boom(page):
        raise AssertionError("OCR must not run for text-layer PDFs")

    monkeypatch.setattr(ingestion, "_ocr_page", boom)
    md, _ = to_markdown("cv.pdf", make_pdf("Jane Doe\nWorkday expert." + FILLER))
    assert "Workday" in md


def test_preprocess_normalizes_ocr_e_bullets():
    md = "e Applied Genetic Algorithm to routing\nreporting flows e« Automated the exports\ne worked on ScrapIt-OS\n"
    out = preprocess(md)
    assert "- Applied Genetic Algorithm" in out
    assert "- worked on ScrapIt-OS" in out
    assert "\n- Automated the exports" in out
    assert "e«" not in out


def make_mixed_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_textbox(pymupdf.Rect(72, 72, 520, 750), "Jane Doe\nWorkday and Excel expert." + FILLER, fontsize=11)
    src = pymupdf.open()
    sp = src.new_page()
    sp.insert_textbox(pymupdf.Rect(72, 72, 520, 750), "SHRM-CP certificate scan", fontsize=11)
    pix = sp.get_pixmap(dpi=150)
    p2 = doc.new_page()
    p2.insert_image(p2.rect, pixmap=pix)
    data = doc.tobytes()
    doc.close()
    return data


def test_mixed_pdf_text_pages_extracted_and_scanned_pages_ocrd(monkeypatch):
    from src.hr_ijp_filter import ingestion

    monkeypatch.setattr(ingestion, "_ocr_page", lambda page: "OCR MARKER CONTENT")
    md, _ = to_markdown("cv.pdf", make_mixed_pdf())
    assert "Workday" in md          # text page: direct extraction
    assert "OCR MARKER CONTENT" in md   # image page: tesseract full-page


def test_mixed_pdf_without_ocr_engine_keeps_text_pages(monkeypatch):
    from src.hr_ijp_filter import ingestion

    def no_engine(page):
        raise RuntimeError("OCR engine not available")

    monkeypatch.setattr(ingestion, "_ocr_page", no_engine)
    md, _ = to_markdown("cv.pdf", make_mixed_pdf())
    assert "Workday" in md          # text pages must survive even with no OCR engine


def make_styled_pdf() -> bytes:
    doc = pymupdf.open()
    p = doc.new_page()
    p.insert_text(pymupdf.Point(40, 50), "Ravi Menon", fontsize=18, fontname="hebo")
    p.insert_textbox(pymupdf.Rect(40, 58, 570, 90), "ravi.menon@corp.in | 9812345678", fontsize=10)
    p.insert_text(pymupdf.Point(40, 120), "EXPERIENCE", fontsize=14, fontname="hebo")
    p.insert_textbox(pymupdf.Rect(40, 128, 570, 240), "Senior HRBP at Zeta, Mumbai\n- Led performance cycles for 800 employees.", fontsize=10)
    p.insert_text(pymupdf.Point(40, 270), "SKILLS", fontsize=14, fontname="hebo")
    p.insert_textbox(pymupdf.Rect(40, 278, 570, 380), "Workday, Darwinbox, Excel, SQL" + FILLER, fontsize=10)
    data = doc.tobytes()
    doc.close()
    return data


def test_text_pdf_extraction_is_complete():
    from src.hr_ijp_filter.sections import split_sections

    md, _ = to_markdown("cv.pdf", make_styled_pdf())
    for expected in ("Ravi Menon", "Led performance", "Workday, Darwinbox"):
        assert expected in md, f"missing: {expected}"
    s = split_sections(md)
    assert "Zeta" in s["experience"]
    assert "Darwinbox" in s["skills"]


def _text_pdf_bytes(text: str = "Skills\nPython, SQL") -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_textbox(pymupdf.Rect(72, 72, 520, 750), text + ("" if len(text) < 5 else FILLER), fontsize=11)
    return doc.tobytes()


def test_to_markdown_returns_ocr_flag_false_for_text_pdf():
    md, ocr_used = to_markdown("x.pdf", _text_pdf_bytes())
    assert "Python" in md
    assert ocr_used is False


def _docx_with_external_image() -> bytes:
    """Minimal docx-shaped zip with a Naukri-style external image relationship."""
    import io as _io
    import zipfile as _zip
    rels = (b'<?xml version="1.0"?><Relationships>'
            b'<Relationship Id="rId9" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" '
            b'Target="https://rdxfootmark.naukri.com/track?x=1"/></Relationships>')
    buf = _io.BytesIO()
    with _zip.ZipFile(buf, "w") as z:
        z.writestr("word/_rels/document.xml.rels", rels)
        z.writestr("word/document.xml", b"<w:document/>")
    return buf.getvalue()


def test_strip_external_images_redirects_tracking_pixel():
    from src.hr_ijp_filter.ingestion import _strip_external_images
    import io as _io
    import zipfile as _zip
    fixed = _strip_external_images(_docx_with_external_image())
    z = _zip.ZipFile(_io.BytesIO(fixed))
    rels = z.read("word/_rels/document.xml.rels")
    assert b"rdxfootmark" not in rels
    assert b'Target="media/stripped_external.png"' in rels
    assert "word/media/stripped_external.png" in z.namelist()


def test_strip_external_images_noop_on_clean_docx():
    from src.hr_ijp_filter.ingestion import _strip_external_images
    import io as _io
    import zipfile as _zip
    buf = _io.BytesIO()
    with _zip.ZipFile(buf, "w") as z:
        z.writestr("word/_rels/document.xml.rels",
                   b'<Relationships><Relationship Id="r1" Type=".../image" Target="media/real.png"/></Relationships>')
    clean = buf.getvalue()
    assert _strip_external_images(clean) is clean  # byte-identical object, untouched


def test_tiny_content_rejected_as_junk():
    import pytest as _pytest
    from src.hr_ijp_filter.ingestion import IngestionError
    tiny = _text_pdf_bytes("m")
    with _pytest.raises(IngestionError, match="too little content"):
        to_markdown("junk.pdf", tiny)
