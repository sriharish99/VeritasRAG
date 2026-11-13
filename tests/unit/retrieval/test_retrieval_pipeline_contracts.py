"""Check retrieval orchestration and routing signals with controlled model scores."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from retrieval.schemas import RoutingSignals


def test_pipeline_combines_searches_forwards_limits_and_derives_signals(pipeline, make_chunk, monkeypatch):
    dense_chunk = make_chunk("a", dense_score=0.9)
    sparse_chunk = make_chunk("b", sparse_score=3.0)
    dense = Mock(return_value=[dense_chunk])
    sparse = Mock(return_value=[sparse_chunk])
    rerank = Mock(return_value=[
        dense_chunk.model_copy(update={"rerank_score": 2.0}),
        sparse_chunk.model_copy(update={"rerank_score": 0.0}),
    ])
    monkeypatch.setattr(pipeline, "retrieve_dense", dense)
    monkeypatch.setattr(pipeline, "retrieve_sparse", sparse)
    monkeypatch.setattr(pipeline, "rerank", rerank)
    nlp = Mock(return_value=SimpleNamespace(ents=[object(), object()]))
    vector, index = Mock(), Mock()
    result, signals = pipeline.retrieve(
        "leave question", vector, index, nlp=nlp, top_k=9, top_n=2, doc_name_filter="Policy",
    )
    dense.assert_called_once_with("leave question", vector, top_k=9, doc_name_filter="Policy")
    sparse.assert_called_once_with("leave question", index, vector, top_k=9, doc_name_filter="Policy")
    candidates = rerank.call_args.args[1]
    assert {chunk.chunk_id for chunk in candidates} == {"a", "b"}
    assert all(chunk.rrf_score is not None for chunk in candidates)
    assert rerank.call_args.kwargs == {"top_n": 2}
    assert [chunk.chunk_id for chunk in result.chunks] == ["a", "b"]
    assert result.query == "leave question" and result.retrieval_time_ms >= 0
    assert signals.top1_score == pytest.approx(0.8808)
    assert signals.score_gap == pytest.approx(0.3808)
    assert signals.entity_count == 2 and signals.query_length_tokens == 3
    pipeline._TOKENIZER.encode.assert_called_once_with("leave question", disallowed_special=())


@pytest.mark.parametrize("empty_query", [False, True])
def test_empty_query_or_no_candidates_returns_default_signals(pipeline, monkeypatch, empty_query):
    dense, sparse, rerank = Mock(return_value=[]), Mock(return_value=[]), Mock(return_value=[])
    monkeypatch.setattr(pipeline, "retrieve_dense", dense)
    monkeypatch.setattr(pipeline, "retrieve_sparse", sparse)
    monkeypatch.setattr(pipeline, "rerank", rerank)
    result, signals = pipeline.retrieve(" " if empty_query else "missing policy", Mock(), Mock())
    assert result.chunks == [] and signals == RoutingSignals()
    if empty_query:
        dense.assert_not_called()
        sparse.assert_not_called()
        rerank.assert_not_called()
        assert result.retrieval_time_ms == 0


def test_single_result_has_zero_gap_and_no_entity_extractor_is_valid(pipeline, make_chunk, monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve_dense", Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "retrieve_sparse", Mock(return_value=[]))
    monkeypatch.setattr(pipeline, "rerank", Mock(return_value=[make_chunk(rerank_score=-1000.0)]))
    _, signals = pipeline.retrieve("leave", Mock(), Mock())
    assert signals.top1_score == 0.0 and signals.score_gap == 0.0
    assert signals.entity_count == 0


def test_search_failure_propagates_instead_of_returning_success(pipeline, monkeypatch):
    monkeypatch.setattr(pipeline, "retrieve_dense", Mock(side_effect=RuntimeError("embedding unavailable")))
    sparse = Mock()
    monkeypatch.setattr(pipeline, "retrieve_sparse", sparse)
    with pytest.raises(RuntimeError, match="embedding unavailable"):
        pipeline.retrieve("leave", Mock(), Mock())
    sparse.assert_not_called()
