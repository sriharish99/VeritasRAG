"""Check opt-in execution and document-scoped retrieval at the graph boundary."""
import asyncio
import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest


@pytest.fixture
def adapter(monkeypatch):
    monkeypatch.setattr("tiktoken.get_encoding", Mock(return_value=Mock()))
    return importlib.import_module("pipeline.nodes.agent_node")


@pytest.mark.parametrize("state", [{"mode": "standard"}, {"mode": "agent", "cache_hit": True}])
def test_standard_or_cached_requests_do_not_invoke_planner(adapter, monkeypatch, state):
    client, planner = Mock(), Mock()
    monkeypatch.setattr(adapter, "_get_groq_client", client)
    monkeypatch.setattr(adapter, "run_bounded_agent", planner)
    assert asyncio.run(adapter.make_agent_node(Mock(), Mock())(state)) == {}
    client.assert_not_called()
    planner.assert_not_called()


def test_adapter_forwards_resolved_question_scope_and_search_correlation(adapter, agent_setup, monkeypatch):
    chunk = agent_setup.chunk("b")
    search = Mock(return_value=(SimpleNamespace(chunks=[chunk]), None))
    monkeypatch.setattr(adapter, "retrieve", search)
    monkeypatch.setattr(adapter, "_get_groq_client", Mock(return_value=Mock()))
    def planner(query, initial, retrieve, client, **kwargs):
        assert query == "resolved question" and kwargs["doc_filter"] == "Policy"
        assert retrieve("focused search", 3, kwargs["doc_filter"]) == [chunk]
        return agent_setup.module.AgentResult(
            selected_chunks=[chunk], planning_calls=2, search_calls=1,
            planning_tokens=40, agent_latency_ms=12, stop_reason="finish",
        )
    monkeypatch.setattr(adapter, "run_bounded_agent", planner)
    state = {"mode": "agent", "query": "it?", "rewritten_query": "resolved question", "doc_filter": "Policy", "correlation_id": "request"}
    result = asyncio.run(adapter.make_agent_node(Mock(), Mock())(state))
    assert result["chunks"] == [chunk] and result["agent_active"]
    assert result["agent_search_calls"] == 1 and result["agent_tool_calls"] == 2
    assert search.call_args.kwargs["doc_name_filter"] == "Policy"
    assert search.call_args.kwargs["correlation_id"] == "request"
    assert search.call_args.kwargs["top_n"] == 3
