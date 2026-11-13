"""Check replacement semantics and persistence without a running database."""
from unittest.mock import Mock

import pytest

from ingestion.bm25_index import BM25Index
from ingestion.vector_store import VectorStore


def test_bm25_replaces_revision_without_duplicates_and_filters_documents(make_chunk, tmp_path):
    index = BM25Index()
    index.build([
        make_chunk("old", text="maternity entitlement"),
        make_chunk("other", "Other", "other", "pension contribution"),
        make_chunk("third", "Third", "third", "travel reimbursement"),
    ])
    replacement = make_chunk("new", doc_id="revision-2", text="paternity entitlement")
    index.update([replacement])
    index.update([replacement])
    assert index.corpus_size == 3
    assert index.search("PATERNITY", 5) == index.search("paternity", 5)
    assert index.search("paternity", 5)[0][0] == "new"
    assert index.search("maternity", 5) == []
    assert index.search("paternity", 5, doc_name_filter="Other") == []
    path = tmp_path / "bm25.pkl"
    index.save(path)
    restored = BM25Index()
    assert restored.load(path)
    assert restored.search("paternity", 5) == index.search("paternity", 5)
    assert restored.remove_doc("revision-2") == 1
    assert restored.search("paternity", 5) == []
    restored.build([])
    assert not restored.is_ready and restored.search("anything", 5) == []


def test_failed_bm25_save_preserves_previous_file(make_chunk, tmp_path, monkeypatch):
    index = BM25Index()
    index.build([make_chunk()])
    path = tmp_path / "bm25.pkl"
    index.save(path)
    previous = path.read_bytes()
    monkeypatch.setattr("ingestion.bm25_index.pickle.dump", Mock(side_effect=OSError("disk full")))
    with pytest.raises(OSError, match="disk full"):
        index.save(path)
    assert path.read_bytes() == previous
    assert not path.with_suffix(".tmp").exists()


def test_vector_store_retains_citation_metadata_and_preserves_replacement_ids(make_chunk, monkeypatch):
    client = Mock()
    monkeypatch.setattr("ingestion.vector_store.QdrantClient", Mock(return_value=client))
    store = VectorStore("unused", 6333)
    chunk = make_chunk("11111111-1111-1111-1111-111111111111")
    chunk.embedding = [0.0] * 768
    store.store_chunks([chunk])
    point = client.upsert.call_args.kwargs["points"][0]
    assert point.id == chunk.chunk_id
    assert point.vector == chunk.embedding
    for field in ("text", "doc_id", "doc_name", "section", "page_no", "contextual_header"):
        assert point.payload[field] == getattr(chunk, field)
    store.delete_doc_chunks("Policy", preserve_chunk_ids=[chunk.chunk_id])
    query_filter = client.delete.call_args.kwargs["points_selector"].filter
    assert query_filter.must[0].key == "doc_name"
    assert query_filter.must[0].match.value == "Policy"
    assert query_filter.must_not[0].has_id == [chunk.chunk_id]
