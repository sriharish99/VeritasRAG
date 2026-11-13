"""Check conversation transitions and admin presentation without browser automation."""
import json
from unittest.mock import Mock

import pytest


@pytest.mark.parametrize("succeeds", [True, False])
def test_new_chat_changes_active_scope_only_after_api_success(views, monkeypatch, succeeds):
    user, _, ui = views
    user._init()
    ui.session_state.vr_conversation_id = "existing"
    ui.session_state.vr_doc_scope = "Old policy"
    ui.session_state.vr_messages = [{"role": "user", "content": "old question"}]
    create = Mock(return_value={"conversation_id": "new"})
    if not succeeds:
        create.side_effect = RuntimeError("API unavailable")
    monkeypatch.setattr(user, "create_conversation", create)
    monkeypatch.setattr(user, "list_conversations", Mock(return_value=[]))
    assert user._new_chat("token", " New policy ") == succeeds
    assert create.call_args.kwargs["doc_filter"] == "New policy"
    if succeeds:
        assert ui.session_state.vr_conversation_id == "new"
        assert ui.session_state.vr_doc_scope == "New policy" and ui.session_state.vr_messages == []
    else:
        assert ui.session_state.vr_conversation_id == "existing"
        assert ui.session_state.vr_doc_scope == "Old policy" and ui.session_state.vr_messages


def test_loading_conversation_restores_sources_and_scope_without_inventing_diagnostics(views, monkeypatch):
    user, _, ui = views
    citations = [{"index": 1, "doc_name": "Policy", "page_no": 3}]
    monkeypatch.setattr(user, "get_conversation_messages", Mock(return_value=[
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer [1].", "citations_json": json.dumps(citations), "verify_verdict": "pass", "model_used": "model"},
    ]))
    assert user._load_conversation("token", {"conversation_id": "chat", "doc_filter": "Policy"})
    assert ui.session_state.vr_doc_scope == "Policy"
    answer = ui.session_state.vr_messages[-1]
    assert answer["citations"] == citations and answer["verify_verdict"] == "pass"
    assert answer["cache_hit"] is answer["correlation_id"] is answer["response_ms"] is None


@pytest.mark.parametrize("role", ["user", "admin"])
def test_request_diagnostics_are_rendered_only_for_admins(views, role):
    user, _, ui = views
    ui.session_state.vr_role = role
    user._render_message({
        "role": "assistant", "content": "answer", "verify_verdict": "pass",
        "citations": [], "correlation_id": "request-id", "model_used": "llama3.1:8b", "response_ms": 123,
    })
    expanders = [call.args[0] for call in ui.expander.call_args_list]
    assert ("Diagnostics" in expanders) == (role == "admin")
    captions = [call.args[0] for call in ui.caption.call_args_list]
    assert any("Citation check passed" in caption for caption in captions)
    assert any("123 ms" in caption for caption in captions) == (role == "admin")


def test_stage_averages_include_repairs_and_exclude_cached_requests(views):
    _, operational, _ = views
    result = operational._aggregate_stage_ms([
        {"cache_hit": False, "latency_per_node": {"retrieval_0": 10, "generation_0": 20, "generation_1": 30}},
        {"cache_hit": False, "latency_per_node": {"retrieval_0": 30, "generation_0": 10}},
        {"cache_hit": True, "latency_per_node": {"generation_0": 999}},
    ])
    assert result == {"retrieval": 20, "generation": 30}
    assert operational._aggregate_stage_ms([]) == {}


def test_job_polling_archives_terminal_results_and_retains_unresolved_jobs(views, monkeypatch):
    _, operational, ui = views
    ui.session_state.vr_active_jobs = [
        {"job_id": name, "doc_name": name} for name in ("done", "failed", "waiting")
    ]
    ui.session_state.vr_doc_list = ["old list"]
    monkeypatch.setattr(operational, "get_job_status", Mock(side_effect=[
        {"status": "complete", "chunk_count": 10}, {"status": "failed", "error_message": "parse error"}, RuntimeError("unreachable"),
    ]))
    assert operational._auto_check_jobs("token")
    assert ui.session_state.vr_active_jobs == [{"job_id": "waiting", "doc_name": "waiting"}]
    assert [item["status"] for item in ui.session_state.vr_job_history] == ["complete", "failed"]
    assert "vr_doc_list" not in ui.session_state
