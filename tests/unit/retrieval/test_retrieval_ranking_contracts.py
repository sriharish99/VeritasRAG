"""Check fusion arithmetic and reranker ordering without loading model weights."""
from unittest.mock import Mock

import pytest

from retrieval import reranker
from retrieval.rrf_fusion import fuse_rrf


def test_rrf_merges_shared_evidence_and_preserves_inputs(make_chunk):
    dense = [make_chunk("a", dense_score=0.9), make_chunk("b", dense_score=0.8)]
    sparse = [make_chunk("b", sparse_score=8.0), make_chunk("c", sparse_score=4.0)]
    before = [chunk.model_dump() for chunk in dense + sparse]
    result = fuse_rrf(dense, sparse, k=60)
    assert [chunk.chunk_id for chunk in result] == ["b", "a", "c"]
    assert result[0].rrf_score == pytest.approx(1 / 62 + 1 / 61, abs=1e-6)
    assert result[0].dense_score == 0.8 and result[0].sparse_score == 8.0
    assert [chunk.model_dump() for chunk in dense + sparse] == before
    assert result[0] is not dense[1]


def test_rrf_ties_are_deterministic_and_empty_input_is_valid(make_chunk):
    result = fuse_rrf([make_chunk("b")], [make_chunk("a")])
    assert [chunk.chunk_id for chunk in result] == ["a", "b"]
    assert fuse_rrf([], []) == []


@pytest.mark.parametrize("invalid", ["k", "dense_duplicates", "sparse_duplicates"])
def test_rrf_rejects_invalid_inputs(make_chunk, invalid):
    duplicate = [make_chunk("a"), make_chunk("a")]
    with pytest.raises(ValueError):
        fuse_rrf(
            duplicate if invalid == "dense_duplicates" else [],
            duplicate if invalid == "sparse_duplicates" else [],
            k=0 if invalid == "k" else 60,
        )


def test_reranking_uses_bodies_orders_negative_scores_and_keeps_metadata(make_chunk, monkeypatch):
    chunks = [make_chunk("a", dense_score=0.9), make_chunk("b", sparse_score=3.0)]
    original = [chunk.model_dump() for chunk in chunks]
    model = Mock()
    model.predict.return_value = [-4.0, -0.8]
    monkeypatch.setattr(reranker, "_get_model", lambda: model)
    result = reranker.rerank("leave", chunks, top_n=1)
    model.predict.assert_called_once_with([
        ("leave", "Leave entitlement is 15 days."),
        ("leave", "Leave entitlement is 15 days."),
    ])
    assert len(result) == 1 and result[0].chunk_id == "b"
    assert result[0].rerank_score == -0.8 and result[0].sparse_score == 3.0
    assert result[0].section == "Leave" and result[0].page_no == 3
    assert [chunk.model_dump() for chunk in chunks] == original


def test_reranking_preserves_text_when_header_is_not_a_prefix(make_chunk, monkeypatch):
    model = Mock()
    model.predict.return_value = [2.0]
    monkeypatch.setattr(reranker, "_get_model", lambda: model)
    chunk = make_chunk(text="A clause with [Source] inside it.")
    assert reranker.rerank("leave", [chunk])[0].chunk_id == chunk.chunk_id
    model.predict.assert_called_once_with([("leave", chunk.text)])


def test_reranking_empty_inputs_and_invalid_limit_do_not_load_model(make_chunk, monkeypatch):
    load = Mock()
    monkeypatch.setattr(reranker, "_get_model", load)
    assert reranker.rerank(" ", [make_chunk()]) == []
    assert reranker.rerank("leave", []) == []
    with pytest.raises(ValueError):
        reranker.rerank("leave", [make_chunk()], top_n=0)
    load.assert_not_called()
