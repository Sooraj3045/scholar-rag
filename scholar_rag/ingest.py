import re

import pymupdf
import requests

from . import config

SECTION_NAMES = {
    "abstract", "introduction", "related work", "background", "preliminaries",
    "method", "methods", "methodology", "approach", "model",
    "experiments", "experimental setup", "results", "evaluation",
    "discussion", "limitations", "conclusion", "conclusions",
    "references", "bibliography", "acknowledgments", "appendix",
}
NUMBERED = re.compile(r"^\d{1,2}(\.\d{1,2}){0,2}\.?\s+[A-Z][A-Za-z0-9 ,:&\-]{2,60}$")
ROMAN = re.compile(r"^[IVX]{1,4}\.\s+[A-Z][A-Z ,:&\-]{2,60}$")


def heading_of(line):
    s = line.strip()
    if not s or len(s) > 70:
        return None
    if s.lower().rstrip(":.") in SECTION_NAMES:
        return s.rstrip(":.")
    if NUMBERED.match(s) or ROMAN.match(s):
        return s
    return None


def is_references(heading):
    bare = re.sub(r"^[\dIVX.\s]+", "", heading).lower()
    return bare in ("references", "bibliography")


def read_pdf(path):
    """returns [(page_number, text)]"""
    pages = []
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = page.get_text()
            text = re.sub(r"-\n(?=[a-z])", "", text)  # undo hyphenation at line ends
            pages.append((i, text))
    return pages


def split_sections(pages):
    """walk the pages line by line and group words under the last heading seen.
    stops at the reference list."""
    sections = []
    cur = {"section": "Front matter", "words": []}
    for page_no, text in pages:
        for line in text.splitlines():
            h = heading_of(line)
            if h:
                if cur["words"]:
                    sections.append(cur)
                if is_references(h):
                    return sections
                cur = {"section": h, "words": []}
                continue
            cur["words"].extend((w, page_no) for w in line.split())
    if cur["words"]:
        sections.append(cur)
    return sections


def chunk_words(words, size, overlap):
    step = size - overlap
    out = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if start > 0 and len(piece) <= overlap:
            break  # already covered by the previous chunk
        if len(piece) < config.MIN_CHUNK_WORDS:
            continue
        out.append((" ".join(w for w, _ in piece), piece[0][1]))
    return out


def build_chunks(paper_id, title, pdf_path, size=None, overlap=None):
    size = size or config.CHUNK_WORDS
    overlap = overlap if overlap is not None else config.CHUNK_OVERLAP
    chunks = []
    for sec in split_sections(read_pdf(pdf_path)):
        for text, page in chunk_words(sec["words"], size, overlap):
            chunks.append({
                "id": f"{paper_id}:{len(chunks)}",
                "paper_id": paper_id,
                "title": title,
                "section": sec["section"],
                "page": page,
                "text": text,
            })
    return chunks


def clean_id(short_id):
    return re.sub(r"v\d+$", "", short_id).replace("/", "_")


def download(url, dest):
    r = requests.get(url, timeout=60, headers={"User-Agent": "scholar-rag"})
    r.raise_for_status()
    dest.write_bytes(r.content)


def add_from_arxiv(store, query, n=3, log=print):
    """index papers from arxiv. the query can be keywords or a list of arxiv ids
    (e.g. "2005.11401, 2004.04906"). ids are more reliable than keyword search."""
    import arxiv

    config.PDF_DIR.mkdir(parents=True, exist_ok=True)
    ids = [t for t in re.split(r"[,\s]+", query.strip())
           if re.fullmatch(r"\d{4}\.\d{4,5}(v\d+)?", t)]
    if ids:
        n = len(ids)
        search = arxiv.Search(id_list=ids)
    else:
        search = arxiv.Search(query=query, max_results=n * 2, sort_by=arxiv.SortCriterion.Relevance)

    added = []
    for res in arxiv.Client().results(search):
        pid = clean_id(res.get_short_id())
        if store.has_paper(pid):
            continue
        pdf = config.PDF_DIR / f"{pid}.pdf"
        if not pdf.exists():
            try:
                download(res.pdf_url, pdf)
            except requests.RequestException as e:
                log(f"could not download {pid}: {e}")
                continue
        chunks = build_chunks(pid, res.title, pdf)
        if not chunks:
            log(f"no text extracted from {pid}, skipping")
            continue
        store.add_chunks(chunks)
        added.append({"id": pid, "title": res.title})
        if len(added) >= n:
            break
    return added