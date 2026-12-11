import pymupdf

from scholar_rag import ingest


def test_heading_detection():
    assert ingest.heading_of("Abstract") == "Abstract"
    assert ingest.heading_of("3.1 Training Setup") == "3.1 Training Setup"
    assert ingest.heading_of("II. RELATED WORK") == "II. RELATED WORK"
    assert ingest.heading_of("We train the model for 10 epochs and report accuracy.") is None
    assert ingest.heading_of("Table 2: 91.2 accuracy") is None


def test_split_sections_stops_at_references():
    pages = [(1, "Abstract\nwe do things\n1 Introduction\nintro words here\nReferences\n[1] some cite")]
    secs = ingest.split_sections(pages)
    assert [s["section"] for s in secs] == ["Abstract", "1 Introduction"]
    assert all("cite" not in w for s in secs for w, _ in s["words"])


def test_chunking_overlap_and_pages():
    words = [(f"w{i}", 1 if i < 100 else 2) for i in range(300)]
    chunks = ingest.chunk_words(words, size=100, overlap=20)
    assert chunks[0][1] == 1
    assert chunks[0][0].split()[-20:] == chunks[1][0].split()[:20]
    assert any(page == 2 for _, page in chunks)


def test_tiny_sections_are_dropped():
    assert ingest.chunk_words([("a", 1)] * 5, size=100, overlap=20) == []


def test_build_chunks_from_real_pdf(tmp_path):
    body = " ".join(["retrieval"] * 80)
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Introduction")
    page.insert_textbox(pymupdf.Rect(72, 90, 520, 400), body)
    path = tmp_path / "p.pdf"
    doc.save(path)
    doc.close()

    chunks = ingest.build_chunks("1234.5678", "A Title", path)
    assert chunks, "expected at least one chunk"
    assert chunks[0]["paper_id"] == "1234.5678"
    assert chunks[0]["section"] == "Introduction"
    assert chunks[0]["page"] == 1
