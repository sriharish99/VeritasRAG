"""Exercise real graph transitions with lightweight replacement stage functions."""
import asyncio
from unittest.mock import Mock

import pytest

from pipeline.schemas import QueryRequest, build_initial_state


def test_initialization_preserves_history_scope_and_rejects_load_failure():
    store = Mock()
    history = [{"role": "user", "content": "leave?"}]
    store.load_history.return_value = (history, "Policy")
    state = build_initial_state(QueryRequest(query="how long?", conversation_id="conversation"), store)
    assert state["doc_filter"] == "Policy" and state["conversation_history"] == history
    assert state["original_query"] == state["query"] == "how long?"
    assert not state["cache_hit"] and state["retry_count"] == 0
    store.load_history.side_effect = RuntimeError("unavailable")
    with pytest.raises(RuntimeError, match="Failed to load conversation"):
        build_initial_state(QueryRequest(query="leave?", conversation_id="conversation"), store)
    with pytest.raises(NotImplementedError):
        build_initial_state(QueryRequest(query="leave?", mode="unknown"))


@pytest.mark.parametrize("path", ["normal", "cache", "rewrite_clarification", "agent_clarification", "repair_pass", "repair_fail"])
def test_graph_shortcuts_and_single_repair_do_not_repeat_retrieval(modules, monkeypatch, path):
    graph = modules.graph
    visited = []
    checks = 0

    def factory(name):
        def make(*args, **kwargs):
            async def node(state):
                nonlocal checks
                visited.append(name)
                if name == "query_rewrite":
                    return {"rewrite_failed": path == "rewrite_clarification"}
                if name == "cache_check":
                    return {"cache_hit": path == "cache"}
                if name == "agent":
                    return {"needs_clarification": path == "agent_clarification"}
                if name == "verification":
                    checks += 1
                    failed = path == "repair_fail" or (path == "repair_pass" and checks == 1)
                    return {"verify_passed": not failed, "retry_count": checks if failed else 0}
                if name == "response_node":
                    return {"final_response": {"answer": "finished"}}
                return {}
            return node
        return make

    names = ["query_rewrite", "cache_check", "retrieval", "agent", "routing_decision", "generation", "verification", "repair", "calibration", "response_node"]
    for name in names:
        monkeypatch.setattr(graph, f"make_{name}_node" if name != "response_node" else "make_response_node", factory(name))
    monkeypatch.setattr(graph, "MAX_RETRY_COUNT", 1)
    compiled = graph.build_graph(Mock(), Mock(), Mock(), Mock())
    result = asyncio.run(compiled.ainvoke(build_initial_state(QueryRequest(query="leave?"))))
    assert result["final_response"]["answer"] == "finished"
    if path == "rewrite_clarification":
        assert visited == ["query_rewrite", "response_node"]
    elif path == "cache":
        assert visited == ["query_rewrite", "cache_check", "response_node"]
    elif path == "agent_clarification":
        assert visited == ["query_rewrite", "cache_check", "retrieval", "agent", "response_node"]
    else:
        assert visited.count("retrieval") == visited.count("generation") == 1
        assert visited.count("repair") == (1 if path.startswith("repair") else 0)
        assert visited.count("verification") == (2 if path.startswith("repair") else 1)
        assert ("calibration" in visited) == (path != "repair_fail")


@pytest.mark.parametrize("failed_signal", [None, "top1_score", "score_gap", "query_length_tokens", "entity_count"])
def test_local_routing_requires_every_strict_threshold(modules, monkeypatch, failed_signal):
    from retrieval.schemas import RoutingSignals
    router = modules.router
    thresholds = {"ROUTING_TOP1": 0.85, "ROUTING_GAP": 0.2, "ROUTING_QUERY_LEN": 25, "ROUTING_ENTITIES": 3}
    for name, value in thresholds.items():
        monkeypatch.setattr(router, name, value)
    monkeypatch.setattr(router, "_write_routing_log", Mock())
    values = dict(top1_score=0.95, score_gap=0.3, query_length_tokens=10, entity_count=1)
    boundaries = dict(top1_score=0.85, score_gap=0.2, query_length_tokens=25, entity_count=3)
    if failed_signal:
        values[failed_signal] = boundaries[failed_signal]
    assert router.DeterministicRouter().route(RoutingSignals(**values)) == (failed_signal is None)


def test_active_agent_uses_cloud_without_calling_standard_router(modules, run_node):
    from retrieval.schemas import RoutingSignals

    router = Mock()
    result = run_node(modules.router_node.make_routing_decision_node(router), {
        "mode": "agent", "agent_active": True, "routing_signals": RoutingSignals(),
    })
    assert result["route"] == "cloud" and not result["use_local"]
    router.route.assert_not_called()
