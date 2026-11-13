"""Check clarification, verification handoff, repair evidence and response persistence."""
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest


@pytest.mark.parametrize("answer", ["standalone leave question", "CLARIFICATION_REQUIRED", ""])
def test_followup_rewrite_updates_question_or_requests_clarification(modules, monkeypatch, run_node, answer):
    from generation.clients import ollama_client
    client = Mock()
    client.complete.return_value = (answer, 10, 3, False)
    monkeypatch.setattr(ollama_client, "OllamaClient", Mock(return_value=client))
    state = {"query": "what about it?", "rewrite_backend": "local", "conversation_history": [
        {"role": "user", "content": "leave?"}, {"role": "assistant", "content": "leave answer"},
    ]}
    result = run_node(modules.rewrite.make_query_rewrite_node(), state)
    assert result["original_query"] == "what about it?"
    if answer == "standalone leave question":
        assert result["query"] == result["rewritten_query"] == answer
        assert result["rewrite_succeeded"] and not result["rewrite_failed"]
    else:
        assert result["rewrite_failed"] and result["needs_clarification"]
        assert result["clarification_question"]


def test_first_turn_does_not_call_rewriter(modules, run_node):
    result = run_node(modules.rewrite.make_query_rewrite_node(), {"query": "leave?", "conversation_history": []})
    assert result["rewritten_query"] == "leave?" and result["rewrite_route"] == "passthrough"
    assert result["rewrite_succeeded"] and not result["rewrite_failed"]


def test_verification_receives_exact_generation_evidence(modules, run_node, draft):
    verifier = Mock()
    verifier.verify = AsyncMock(return_value=SimpleNamespace(verdict="pass", passed=True, flagged_sentences=[]))
    result = run_node(modules.verification.make_verification_node(verifier), {
        "answer": draft.answer, "generation_result": draft, "query": "leave?", "correlation_id": "request",
    })
    verifier.verify.assert_awaited_once_with(
        answer_text=draft.answer, evidence_texts=draft.evidence_texts,
        evidence_chunk_ids=draft.evidence_chunk_ids, correlation_id="request", query="leave?",
    )
    assert result["verify_passed"]


@pytest.mark.parametrize("flag", ["truncated", "has_invalid_citations"])
def test_unusable_generation_is_rejected_before_sentence_checks(modules, run_node, draft, flag):
    verifier = Mock()
    verifier.verify = AsyncMock()
    result = run_node(modules.verification.make_verification_node(verifier), {
        "generation_result": draft.model_copy(update={flag: True}), "retry_count": 0,
    })
    assert not result["verify_passed"] and result["retry_count"] == 1
    verifier.verify.assert_not_awaited()


def test_repair_preserves_evidence_backend_and_accumulates_usage(modules, monkeypatch, run_node, draft):
    from generation.clients import ollama_client
    from retrieval.schemas import RetrievedChunk
    chunk = RetrievedChunk(chunk_id="chunk-1", doc_id="doc", doc_name="Policy", section="Leave", page_no=1, text="policy text", contextual_header="")
    client = Mock(model_name="local-test")
    client.complete.return_value = ("Repaired answer [1].", 30, 8, False)
    monkeypatch.setattr(ollama_client, "OllamaClient", Mock(return_value=client))
    monkeypatch.setattr(modules.repair, "build_evidence_block", Mock(return_value=("[1] policy text", 1)))
    result = run_node(modules.repair.make_repair_node(), {
        "query": "leave?", "answer": "Uncited answer.", "generation_result": draft,
        "chunks": [chunk], "use_local": True, "retry_count": 1,
        "total_prompt_tokens": 10, "total_completion_tokens": 5,
        "verify_result": SimpleNamespace(flagged_sentences=["Uncited answer."]),
    })
    repaired = result["generation_result"]
    assert repaired.evidence_texts == draft.evidence_texts
    assert repaired.evidence_chunk_ids == draft.evidence_chunk_ids
    assert repaired.citations[0].chunk_id == "chunk-1"
    assert result["total_prompt_tokens"] == 40 and result["total_completion_tokens"] == 13
    content = client.complete.call_args.args[0][1]["content"]
    assert "[1] policy text" in content and "Uncited answer." in content


def test_clarification_is_returned_and_save_failure_does_not_lose_it(modules, monkeypatch, run_node):
    store = Mock()
    store.save_turn.side_effect = RuntimeError("database unavailable")
    monkeypatch.setattr(modules.response, "get_doc_version_hash", lambda: "revision")
    monkeypatch.setattr(modules.response.TraceStore, "get", Mock(return_value=Mock()))
    result = run_node(modules.response.make_response_node(store), {
        "needs_clarification": True, "clarification_question": "Which policy?",
        "query": "it?", "original_query": "it?", "conversation_id": "conversation",
    })
    response = result["final_response"]
    assert response["answer"] == "Which policy?" and response["needs_clarification"]
    assert response["verify_verdict"] == "clarification" and response["citations"] == []
    assert store.save_turn.call_count == 1
