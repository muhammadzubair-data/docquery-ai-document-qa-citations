import io

import docx
import pytest

from docquery.ingest import (MAX_FILES, IngestError, chunk_documents, parse_markdown, read_upload, sentences)
from tests.conftest import ROOT


def test_samples_load(docs):
    assert len(docs) == 7
    assert all(d.sections and d.words > 100 for d in docs)


def test_markdown_headings_become_sections():
    d = parse_markdown("x.md", "# Title\n\nIntro text here.\n\n## Part A\n\nAlpha one. Alpha two.\n\n## Part B\n\nBeta.")
    assert d.title == "Title"
    assert [s.heading for s in d.sections][-2:] == ["Part A", "Part B"]


def test_sentences_keep_decimals_and_abbreviations():
    s = sentences("The limit is $1.50 per km. Claims go to e.g. finance. Done!")
    assert s[0] == "The limit is $1.50 per km."
    assert len(s) <= 3


def test_chunks_respect_size_and_keep_metadata(docs):
    chunks = chunk_documents(docs, max_words=80)
    assert all(len(c.text.split()) <= 80 + 40 for c in chunks)
    assert len({c.id for c in chunks}) == len(chunks)
    assert all(c.doc and c.heading for c in chunks)
    assert len(chunks) > len(chunk_documents(docs, max_words=200))


def test_docx_upload_reads_headings():
    d = read_upload("office_guide.docx", (ROOT / "sample_uploads/office_guide.docx").read_bytes())
    assert "Meeting rooms" in [s.heading for s in d.sections]
    assert d.source == "upload"


def test_pdf_upload_keeps_pages_and_headings():
    d = read_upload("benefits_overview.pdf", (ROOT / "sample_uploads/benefits_overview.pdf").read_bytes())
    heads = {s.heading: s.page for s in d.sections}
    assert heads.get("Pension") == 1 and heads.get("Cycle to work") == 2


def test_text_upload_and_encoding():
    d = read_upload("notes.txt", "Café opening hours are 8am to 6pm on weekdays.".encode("latin-1"))
    assert "Café" in d.sections[0].text


@pytest.mark.parametrize("name,raw,msg", [
    ("bad.exe", b"x", "unsupported"),
    ("empty.txt", b"   ", "too little text"),
    ("broken.pdf", b"not a pdf", "PDF"),
    ("broken.docx", b"not a docx", "Word"),
])
def test_bad_uploads_raise_clear_errors(name, raw, msg):
    with pytest.raises(IngestError, match=msg):
        read_upload(name, raw)


def test_too_large_upload_rejected():
    with pytest.raises(IngestError, match="MB"):
        read_upload("big.txt", b"word " * 1_200_000)


def test_docx_without_headings_still_works():
    buf = io.BytesIO()
    d = docx.Document()
    d.add_paragraph("All visitors must sign in at reception and wear a badge at all times.")
    d.save(buf)
    doc = read_upload("plain.docx", buf.getvalue())
    assert doc.sections and "badge" in doc.sections[0].text


def test_max_files_constant():
    assert MAX_FILES == 10
