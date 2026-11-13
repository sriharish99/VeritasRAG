"""Protect cache eligibility, scope boundaries and best-effort storage."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


def test_scoped_requests_bypass_cache_without_embedding(modules, monkeypatch, run_node):
    embed, cache = Mock(), Mock()
    monkeypatch.setattr(modules.cache_node, "embed_text", embed)
    result = run_node(modules.cache_node.make_cache_check_node(cache), {"query": "leave?", "doc_filter": "Policy"})
    assert not result["cache_hit"]
    embed.assert_not_called()
    cache.check.assert_not_called()


def test_cache_lookup_uses_resolved_query_and_lookup_failure_becomes_miss(modules, monkeypatch, run_node):
    embed = Mock(return_value=[0.1])
    cache = Mock()
    cache.check.side_effect = RuntimeError("cache unavailable")
    monkeypatch.setattr(modules.cache_node, "embed_text", embed)
    result = run_node(modules.cache_node.make_cache_check_node(cache), {"query": "it?", "rewritten_query": "maternity leave?"})
    embed.assert_called_once_with("maternity leave?")
    assert not result["cache_hit"] and result["query_embedding"] == [0.1]


@pytest.mark.parametrize("invalid", ["version", "verdict", "citation"])
def test_semantic_cache_rejects_unusable_entries(modules, monkeypatch, invalid):
    store = Mock()
    monkeypatch.setattr(modules.cache, "get_doc_version_hash", lambda: "" if invalid == "version" else "revision")
    store.search_cache.return_value = SimpleNamespace(id="entry", payload={
        "answer": "answer", "model": "model", "verify_verdict": "neutral" if invalid == "verdict" else "pass",
        "citations": [{"bad": "record"}] if invalid == "citation" else [],
    })
    assert modules.cache.SemCache(store).check([0.1]) is None
    if invalid == "version":
        store.search_cache.assert_not_called()


@pytest.mark.parametrize("verdict", ["pass", "neutral"])
def test_only_passing_answers_attempt_cache_write_and_failure_preserves_response(modules, run_node, draft, verdict):
    cache = Mock()
    cache.store.side_effect = RuntimeError("write unavailable")
    result = run_node(modules.calibration.make_calibration_node(cache), {
        "query": "leave?", "rewritten_query": "standalone question", "answer": draft.answer,
        "citations": [], "verify_verdict": verdict, "generation_result": draft, "query_embedding": [0.1],
    })
    assert result["final_response"]["answer"] == draft.answer
    if verdict == "pass":
        assert cache.store.call_count == 1
        assert cache.store.call_args.args[1] == "standalone question"
    else:
        cache.store.assert_not_called()
