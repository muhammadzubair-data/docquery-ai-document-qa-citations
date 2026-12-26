"""Reading documents (Markdown, text, PDF, Word) and splitting them into chunks
that keep their source, section heading and page for citations."""
from __future__ import annotations

import io
import re
from dataclasses import dataclass, field
from pathlib import Path

MAX_FILE_BYTES = 5 * 1024 * 1024
MAX_FILES = 10
MAX_CHARS = 2_000_000
SUPPORTED = (".md", ".txt", ".pdf", ".docx")


class IngestError(ValueError):
    pass


@dataclass
class Section:
    heading: str
    text: str
    page: int | None = None


@dataclass
class Document:
    name: str
    title: str
    sections: list[Section]
    source: str = "sample"          # "sample" or "upload"
    notes: list[str] = field(default_factory=list)

    @property
    def words(self) -> int:
        return sum(len(s.text.split()) for s in self.sections)


@dataclass
class Chunk:
    id: str
    doc: str
    title: str
    heading: str
    text: str
    page: int | None = None

    @property
    def citation(self) -> str:
        where = f"{self.title} › {self.heading}" if self.heading and self.heading != self.title else self.title
        return f"{where} (p. {self.page})" if self.page else where


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def sentences(text: str) -> list[str]:
    text = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SENT.split(text) if s.strip()]


# ---------------------------------------------------------------- readers
def parse_markdown(name: str, text: str, source: str = "sample") -> Document:
    title, sections, heading, buf = None, [], "", []
    for line in text.splitlines():
        m = re.match(r"^(#{1,6})\s+(.*)", line)
        if m:
            if buf and " ".join(buf).strip():
                sections.append(Section(heading or (title or name), "\n".join(buf).strip()))
            buf = []
            level, h = len(m.group(1)), m.group(2).strip()
            if level == 1 and title is None:
                title = h
                heading = h
            else:
                heading = h
        else:
            buf.append(line)
    if buf and " ".join(buf).strip():
        sections.append(Section(heading or (title or name), "\n".join(buf).strip()))
    return Document(name=name, title=title or Path(name).stem.replace("_", " ").title(), sections=sections, source=source)


def parse_text(name: str, text: str, source: str = "upload") -> Document:
    if re.search(r"^#{1,6}\s", text, flags=re.M):
        return parse_markdown(name, text, source)
    title = Path(name).stem.replace("_", " ").replace("-", " ").title()
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    sections, heading, buf = [], title, []
    for p in paras:
        # a short line without final punctuation followed by text reads as a heading
        if len(p) < 80 and "\n" not in p and not p.endswith((".", ":", "?", "!")) and len(p.split()) <= 10:
            if buf:
                sections.append(Section(heading, "\n\n".join(buf)))
            heading, buf = p, []
        else:
            buf.append(p)
    if buf:
        sections.append(Section(heading, "\n\n".join(buf)))
    return Document(name=name, title=title, sections=sections, source=source)


def parse_pdf(name: str, raw: bytes) -> Document:
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            raise IngestError(f"{name}: the PDF is password-protected.")
        pages = [(i + 1, (p.extract_text() or "").strip()) for i, p in enumerate(reader.pages)]
    except IngestError:
        raise
    except Exception as exc:  # pypdf raises many types for broken files
        raise IngestError(f"{name}: could not read the PDF ({type(exc).__name__}).") from exc
    title = Path(name).stem.replace("_", " ").replace("-", " ").title()
    sections: list[Section] = []
    heading = None
    for n, text in pages:
        if len(text.split()) < 5:
            continue
        heading, page_sections = _split_pdf_page(text, n, heading)
        sections.extend(page_sections)
    if sections and sections[0].heading == "Page 1":
        first = sections[0].text.split("\n")[0].strip()
        if 0 < len(first.split()) <= 8 and not first.endswith("."):
            title = first
    doc = Document(name=name, title=title, sections=sections, source="upload")
    empty = sum(1 for _, t in pages if len(t.split()) < 5)
    if empty == len(pages):
        raise IngestError(f"{name}: no text found. It may be a scanned PDF; OCR is not included.")
    if empty:
        doc.notes.append(f"{name}: {empty} of {len(pages)} pages had no extractable text (scanned images?).")
    return doc


def _is_heading(line: str) -> bool:
    words = line.split()
    return 0 < len(words) <= 8 and not line.rstrip().endswith((".", ",", ";", ":", "?", "!")) and line[:1].isupper()


def _split_pdf_page(text: str, page: int, carry: str | None) -> tuple[str | None, list[Section]]:
    """Use short title-like lines as section headings; otherwise label sections by page."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    out, heading, buf = [], carry, []
    for i, ln in enumerate(lines):
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        if _is_heading(ln) and len(nxt.split()) > 8:
            if buf:
                out.append(Section(heading or f"Page {page}", " ".join(buf), page=page))
            heading, buf = ln, []
        else:
            buf.append(ln)
    if buf:
        out.append(Section(heading or f"Page {page}", " ".join(buf), page=page))
    return heading, out


def parse_docx(name: str, raw: bytes) -> Document:
    import docx
    try:
        d = docx.Document(io.BytesIO(raw))
    except Exception as exc:
        raise IngestError(f"{name}: could not read the Word file ({type(exc).__name__}).") from exc
    title = Path(name).stem.replace("_", " ").replace("-", " ").title()
    sections, heading, buf = [], title, []
    for p in d.paragraphs:
        text = p.text.strip()
        if not text:
            continue
        style = (p.style.name or "").lower() if p.style is not None else ""
        if style.startswith("heading") or style == "title":
            if buf:
                sections.append(Section(heading, "\n\n".join(buf)))
            if style == "title":
                title = text
            heading, buf = text, []
        else:
            buf.append(text)
    for table in d.tables:
        for row in table.rows:
            cells = [c.text.strip() for c in row.cells if c.text.strip()]
            if cells:
                buf.append(" | ".join(cells))
    if buf:
        sections.append(Section(heading, "\n\n".join(buf)))
    return Document(name=name, title=title, sections=sections, source="upload")


def read_upload(name: str, raw: bytes) -> Document:
    ext = Path(name).suffix.lower()
    if ext not in SUPPORTED:
        raise IngestError(f"{name}: unsupported type. Use {', '.join(SUPPORTED)}.")
    if not raw:
        raise IngestError(f"{name}: the file is empty.")
    if len(raw) > MAX_FILE_BYTES:
        raise IngestError(f"{name}: larger than 5 MB.")
    if ext == ".pdf":
        doc = parse_pdf(name, raw)
    elif ext == ".docx":
        doc = parse_docx(name, raw)
    else:
        try:
            text = raw.decode("utf-8-sig")
        except UnicodeDecodeError:
            text = raw.decode("latin-1")
        doc = parse_markdown(name, text, "upload") if ext == ".md" else parse_text(name, text)
    if not doc.sections or doc.words < 5:
        raise IngestError(f"{name}: too little text to index.")
    return doc


def load_samples(folder: str | Path) -> list[Document]:
    return [parse_markdown(p.name, p.read_text(encoding="utf-8"))
            for p in sorted(Path(folder).glob("*.md"))]


# ---------------------------------------------------------------- chunking
def chunk_documents(docs: list[Document], max_words: int = 120, overlap: int = 1) -> list[Chunk]:
    """Split each section into chunks of whole sentences up to max_words, repeating
    `overlap` sentences between consecutive chunks of the same section."""
    chunks: list[Chunk] = []
    for d in docs:
        n = 0
        for s in d.sections:
            sents = sentences(s.text)
            i = 0
            while i < len(sents):
                cur, words, j = [], 0, i
                while j < len(sents) and (words + len(sents[j].split()) <= max_words or not cur):
                    cur.append(sents[j])
                    words += len(sents[j].split())
                    j += 1
                n += 1
                chunks.append(Chunk(id=f"{Path(d.name).stem}#{n}", doc=d.name, title=d.title, heading=s.heading,
                                    text=" ".join(cur), page=s.page))
                if j >= len(sents):
                    break
                i = max(j - overlap, i + 1)
    return chunks
