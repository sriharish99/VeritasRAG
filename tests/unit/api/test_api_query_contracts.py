"""Validate HTTP input, ownership, administrative settings and error boundaries."""
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("body", [{"query": " "}, {"query": "leave?", "mode": "unknown"}])
def test_invalid_query_is_rejected_before_graph_execution(api_client, body):
    response = api_client.client.post("/query", json=body, headers=api_client.headers["user"])
    assert response.status_code == 422
    api_client.graph.ainvoke.assert_not_awaited()


def test_query_uses_server_rewriter_and_header_correlation_id(api_client):
    response = api_client.client.post("/query", json={
        "query": "leave?", "rewrite_backend": "local", "correlation_id": "body-id", "mode": "agent",
    }, headers={**api_client.headers["user"], "X-Correlation-ID": "header-id"})
    assert response.status_code == 200
    assert response.json()["answer"] == "Policy answer."
    assert response.json()["correlation_id"] == response.headers["X-Correlation-ID"] == "header-id"
    state = api_client.graph.ainvoke.call_args.args[0]
    assert state["rewrite_backend"] == "cloud" and state["mode"] == "agent"


def test_query_cannot_use_another_owners_conversation(api_client, monkeypatch):
    lookup = Mock(return_value=None)
    monkeypatch.setattr(api_client.modules.query, "get_conversation", lookup)
    response = api_client.client.post("/query", json={"query": "leave?", "conversation_id": "other-chat"}, headers=api_client.headers["user"])
    assert response.status_code == 404
    assert lookup.call_args.args[1] == "other-chat"
    assert lookup.call_args.args[2]
    api_client.graph.ainvoke.assert_not_awaited()


def test_pipeline_errors_return_generic_error_without_internal_details(api_client):
    api_client.graph.ainvoke.side_effect = RuntimeError("private provider details")
    response = api_client.client.post("/query", json={"query": "leave?"}, headers=api_client.headers["user"])
    assert response.status_code == 500
    assert response.json()["detail"] == "An internal error occurred."


def test_trace_failure_does_not_discard_answer(api_client, monkeypatch):
    monkeypatch.setattr("db.repository.save_query_trace", Mock(side_effect=RuntimeError("database unavailable")))
    response = api_client.client.post("/query", json={"query": "leave?"}, headers=api_client.headers["user"])
    assert response.status_code == 200 and response.json()["answer"] == "Policy answer."


def test_clarification_fields_reach_client(api_client):
    api_client.graph.ainvoke.return_value = {"final_response": {
        "answer": "Which policy?", "citations": [], "model_used": "",
        "verify_verdict": "clarification", "needs_clarification": True,
        "clarification_question": "Which policy?",
    }}
    response = api_client.client.post("/query", json={"query": "what about it?"}, headers=api_client.headers["user"])
    assert response.status_code == 200 and response.json()["needs_clarification"]
    assert response.json()["clarification_question"] == "Which policy?"
