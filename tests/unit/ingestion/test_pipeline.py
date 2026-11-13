"""Protect ingestion write ordering and prevent destructive writes on early failures."""
import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from ingestion.schemas import ParsedPage


@pytest.fixture
def setup_pipeline(chunker, monkeypatch, tmp_path):
    pipeline = importlib.import_module("ingestion.pipeline")
    path = tmp_path / "policy.pdf"
    path.write_bytes(b"document bytes")
    parsed = Mock(return_value=[ParsedPage(text="## LEAVE\nEntitlement is 15 days.", page_no=4)])
    monkeypatch.setattr(pipeline.PyMuPDFParser, "parse", parsed)
    monkeypatch.setattr(pipeline, "get_settings", lambda: SimpleNamespace(bm25_index_path=str(tmp_path / "index.pkl")))
    embedding = Mock(return_value=[[0.0] * 768])
    monkeypatch.setattr(pipeline, "embed_batch", embedding)
    operations = Mock()
    return pipeline, path, parsed, embedding, operations


def test_ingestion_embeds_then_replaces_both_indexes(setup_pipeline):
    pipeline, path, _, embedding, operations = setup_pipeline
    result = pipeline.ingest_document(str(path), "Policy", operations.vector, operations.bm25)
    assert result.chunks_created == 1
    calls = operations.mock_calls
    assert [call[0] for call in calls] == [
        "vector.store_chunks", "vector.delete_doc_chunks", "bm25.update", "bm25.save",
    ]
    chunk = calls[0].args[0][0]
    assert chunk.embedding == [0.0] * 768
    assert chunk.doc_id == result.doc_id and chunk.page_no == 4
    embedding.assert_called_once_with([chunk.text])
    assert calls[1].kwargs["preserve_chunk_ids"] == [chunk.chunk_id]
    assert calls[2].args[0] == [chunk]


@pytest.mark.parametrize("content", [[], [ParsedPage(text="## LEAVE\n", page_no=1)]])
def test_empty_documents_do_not_change_indexes(setup_pipeline, content):
    pipeline, path, parsed, embedding, operations = setup_pipeline
    parsed.return_value = content
    assert pipeline.ingest_document(str(path), "Policy", operations.vector, operations.bm25).chunks_created == 0
    embedding.assert_not_called()
    assert operations.mock_calls == []


def test_embedding_failure_does_not_remove_existing_content(setup_pipeline):
    pipeline, path, _, embedding, operations = setup_pipeline
    embedding.side_effect = RuntimeError("embedding unavailable")
    with pytest.raises(RuntimeError, match="embedding unavailable"):
        pipeline.ingest_document(str(path), "Policy", operations.vector, operations.bm25)
    assert operations.mock_calls == []


def test_vector_write_failure_does_not_delete_or_publish_keyword_entries(setup_pipeline):
    pipeline, path, _, _, operations = setup_pipeline
    operations.vector.store_chunks.side_effect = RuntimeError("storage unavailable")
    with pytest.raises(RuntimeError, match="storage unavailable"):
        pipeline.ingest_document(str(path), "Policy", operations.vector, operations.bm25)
    operations.vector.delete_doc_chunks.assert_not_called()
    operations.bm25.update.assert_not_called()


def test_document_identity_depends_on_bytes_not_filename(setup_pipeline, tmp_path):
    pipeline, path, _, _, _ = setup_pipeline
    copy = tmp_path / "renamed.pdf"
    copy.write_bytes(path.read_bytes())
    assert pipeline._compute_doc_id(str(copy)) == pipeline._compute_doc_id(str(path))
    copy.write_bytes(b"updated document")
    assert pipeline._compute_doc_id(str(copy)) != pipeline._compute_doc_id(str(path))
