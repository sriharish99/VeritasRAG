"""Protect document scope, source metadata and ranked payload hydration."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from retrieval import dense_retriever, sparse_retriever


def test_dense_search_forwards_scope_and_skips_missing_text(make_chunk, monkeypatch):
    chunk = make_chunk()
    store = Mock()
    store.search.return_value = [
        SimpleNamespace(id=chunk.chunk_id, score=0.87654321, payload=chunk.model_dump()),
        SimpleNamespace(id="empty", score=0.5, payload=None),
    ]
    embed = Mock(return_value=[0.1, 0.2])
    monkeypatch.setattr(dense_retriever, "embed_text", embed)
    result = dense_retriever.retrieve_dense("leave", store, top_k=7, doc_name_filter="Policy")
    embed.assert_called_once_with("leave")
    store.search.assert_called_once_with([0.1, 0.2], top_k=7, doc_name_filter="Policy")
    assert len(result) == 1 and result[0].dense_score == 0.876543
    for field in ("chunk_id", "doc_id", "doc_name", "section", "page_no", "text", "contextual_header"):
        assert getattr(result[0], field) == getattr(chunk, field)


def test_blank_dense_query_does_not_embed_or_search(monkeypatch):
    embed = Mock()
    store = Mock()
    monkeypatch.setattr(dense_retriever, "embed_text", embed)
    assert dense_retriever.retrieve_dense(" \n", store) == []
    embed.assert_not_called()
    store.search.assert_not_called()


def test_sparse_search_restores_order_and_rechecks_scope(make_chunk):
    index, store = Mock(), Mock()
    index.search.return_value = [("a", 5.0), ("b", 4.0), ("missing", 3.0), ("wrong", 2.0), ("empty", 1.0)]
    store.retrieve_by_ids.return_value = [
        SimpleNamespace(id="b", payload=make_chunk("b").model_dump()),
        SimpleNamespace(id="wrong", payload=make_chunk("wrong", doc_name="Other").model_dump()),
        SimpleNamespace(id="empty", payload={}),
        SimpleNamespace(id="a", payload=make_chunk("a").model_dump()),
    ]
    result = sparse_retriever.retrieve_sparse("leave", index, store, top_k=5, doc_name_filter="Policy")
    index.search.assert_called_once_with("leave", top_k=5, doc_name_filter="Policy")
    store.retrieve_by_ids.assert_called_once_with(["a", "b", "missing", "wrong", "empty"])
    assert [(chunk.chunk_id, chunk.sparse_score) for chunk in result] == [("a", 5.0), ("b", 4.0)]
    assert result[0].page_no == 3 and result[0].section == "Leave"


@pytest.mark.parametrize("ready", [False, True])
def test_sparse_search_without_index_or_hits_does_not_fetch_payloads(ready):
    index, store = Mock(), Mock()
    index.is_ready = ready
    index.search.return_value = []
    assert sparse_retriever.retrieve_sparse("leave", index, store) == []
    store.retrieve_by_ids.assert_not_called()
    if not ready:
        index.search.assert_not_called()
