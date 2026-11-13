"""Protect section attribution and readable, page-local evidence."""
from ingestion.normalizer import normalise, remove_repeated_headers_footers
from ingestion.schemas import ParsedPage
from ingestion.section_detector import find_heading_positions


def test_normalization_preserves_values_and_tables():
    text = "## **LEAVE**\nEntitle-\nment: 15 days.\n\n| Item | Days |\n| --- | --- |\n| Leave | 15 |\n\\# Not reimbursable."
    cleaned = normalise(text)
    assert "Entitlement: 15 days." in cleaned
    assert "| --- | --- |" in cleaned
    assert "| Leave | 15 |" in cleaned
    assert "#" not in cleaned


def test_repeated_lines_count_pages_and_preserve_tables():
    pages = [f"Policy manual\nUnique {i}\n| repeated table row |" for i in range(3)]
    cleaned = remove_repeated_headers_footers(pages)
    assert all("Policy manual" not in page for page in cleaned)
    assert all("| repeated table row |" in page for page in cleaned)
    assert "Repeated clause" in remove_repeated_headers_footers(
        ["Repeated clause\nRepeated clause\nRepeated clause"]
    )[0]


def test_headings_ignore_prose_and_reset_previous_branch():
    ancestry = {}
    text = "# LEAVE\n## 5.3 HALF PAY LEAVE\n### 5.3.1 Leave is credited twice.\n\\# Not a heading\n## 5.4 COMMUTED LEAVE\n"
    headings = find_heading_positions(text, ancestry)
    assert [label for _, label in headings] == [
        "LEAVE", "LEAVE > 5.3 HALF PAY LEAVE", "LEAVE > 5.4 COMMUTED LEAVE",
    ]
    assert ancestry == {1: "LEAVE", 2: "5.4 COMMUTED LEAVE"}
    assert all(text[offset:].startswith("#") for offset, _ in headings)
    assert find_heading_positions("(1) OFFICE HOURS\n1.1 Staff must attend.\n", {}) == [(0, "(1) OFFICE HOURS")]


def test_chunking_carries_heading_to_next_page_and_keeps_clauses_together(chunker):
    chunks = chunker.chunk_document([
        ParsedPage(text="# LEAVE\n## PATERNITY LEAVE\n", page_no=2, doc_id="doc"),
        ParsedPage(text="5.7.1 Entitlement is 15 days.\n5.7.2 Approval is required.", page_no=3, doc_id="doc"),
    ], "Policy")
    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk.page_no == 3 and chunk.doc_id == "doc"
    assert chunk.section == "LEAVE > PATERNITY LEAVE"
    assert "5.7.1" in chunk.text and "5.7.2" in chunk.text
    assert chunk.text.startswith("[Document: Policy | Section: LEAVE > PATERNITY LEAVE | Page: 3]\n")


def test_long_sections_split_within_body_budget_and_keep_page_identity(chunker, monkeypatch):
    monkeypatch.setattr(chunker, "CHUNK_SIZE_TOKENS", 20)
    monkeypatch.setattr(chunker, "CHUNK_OVERLAP_TOKENS", 4)
    body = " ".join(f"word{i}" for i in range(50))
    chunks = chunker.chunk_document([
        ParsedPage(text=body, page_no=1), ParsedPage(text=body, page_no=2),
    ], "Policy")
    first = [c for c in chunks if c.page_no == 1]
    second = [c for c in chunks if c.page_no == 2]
    assert len(first) > 1 and len(first) == len(second)
    bodies = [c.text.split("\n", 1)[1] for c in first]
    assert all(chunker._count_tokens(text) <= 20 for text in bodies)
    assert bodies[0].split()[-4:] == bodies[1].split()[:4]
    assert set(body.split()) <= set(" ".join(bodies).split())
    assert {c.chunk_id for c in first}.isdisjoint(c.chunk_id for c in second)


def test_chunk_identity_uses_full_text_and_document_name(chunker):
    prefix = "shared opening " * 30
    original = chunker._make_chunk_id("Policy", prefix + "first")
    assert original == chunker._make_chunk_id("Policy", prefix + "first")
    assert original != chunker._make_chunk_id("Policy", prefix + "second")
    assert original != chunker._make_chunk_id("Other policy", prefix + "first")
