"""Cross-component checks with embedded stores, not live model-quality tests."""
import pytest

from config.constants import FALLBACK_MESSAGE
from db.models import QueryTrace
from ingestion.bm25_index import BM25Index
from retrieval.sparse_retriever import retrieve_sparse


pytestmark = pytest.mark.integration


def seed_corpus(application):
    application.ingest("Leave", "## PATERNITY LEAVE\nPaternity entitlement is 15 days.")
    application.ingest("Travel", "## TRAVEL\nTravel reimbursement requires receipts.")
    application.ingest("Pension", "## PENSION\nPension contributions are recorded monthly.")


def new_chat(application):
    response = application.client.post("/conversations", json={"session_id": "test-session", "doc_filter": "Leave"}, headers=application.headers["owner"])
    assert response.status_code == 201
    return response.json()["conversation_id"]


def test_ingestion_replacement_updates_vector_and_persisted_keyword_evidence(application):
    seed_corpus(application)
    before = application.vectors.search([1.0] + [0.0] * 767, 5, "Leave")
    assert len(before) == 1 and "15 days" in before[0].payload["text"]
    old_id = str(before[0].id)
    application.ingest("Leave", "## PATERNITY LEAVE\nPaternity entitlement is 20 days.")
    after = application.vectors.search([1.0] + [0.0] * 767, 5, "Leave")
    assert len(after) == 1 and str(after[0].id) != old_id
    assert "20 days" in after[0].payload["text"]
    assert application.vectors.retrieve_by_ids([old_id]) == []
    restored = BM25Index()
    assert restored.load(application.index_path) and restored.corpus_size == 3
    hits = retrieve_sparse("paternity", restored, application.vectors, doc_name_filter="Leave")
    assert len(hits) == 1 and hits[0].chunk_id == str(after[0].id)
    assert hits[0].doc_name == "Leave" and hits[0].page_no == 1


def test_authenticated_query_and_followup_preserve_scope_history_and_metrics(application):
    seed_corpus(application)
    conversation = new_chat(application)
    application.complete.side_effect = [
        ("The entitlement is 15 days [1].", 40, 12, False),
        ("How long is paternity leave?", 20, 8, False),
        ("Paternity leave is 15 days [1].", 40, 12, False),
    ]
    for question in ("What is paternity leave entitlement?", "How long is it?"):
        response = application.client.post("/query", json={"query": question, "conversation_id": conversation}, headers=application.headers["owner"])
        assert response.status_code == 200
        body = response.json()
        assert body["verify_verdict"] == "pass" and body["citations"][0]["doc_name"] == "Leave"
        assert body["correlation_id"] == response.headers["X-Correlation-ID"]
    assert application.complete.call_count == 3
    messages = application.client.get(f"/conversations/{conversation}/messages", headers=application.headers["owner"])
    assert messages.status_code == 200
    assert [row["role"] for row in messages.json()] == ["user", "assistant", "user", "assistant"]
    assert messages.json()[2]["content"] == "How long is it?"
    denied = application.client.post("/query", json={"query": "leave?", "conversation_id": conversation}, headers=application.headers["other"])
    assert denied.status_code == 404 and application.complete.call_count == 3
    with application.factory() as db:
        traces = db.query(QueryTrace).all()
        assert len(traces) == 2
        assert any(row.rewritten_query == "How long is paternity leave?" for row in traces)


def test_uncited_draft_is_repaired_once_then_persisted_as_fallback(application):
    seed_corpus(application)
    conversation = new_chat(application)
    application.complete.return_value = ("The entitlement is 15 days.", 40, 12, False)
    response = application.client.post("/query", json={"query": "What is paternity leave entitlement?", "conversation_id": conversation}, headers=application.headers["owner"])
    assert response.status_code == 200
    assert response.json()["answer"] == FALLBACK_MESSAGE and response.json()["citations"] == []
    assert application.complete.call_count == 2
    with application.factory() as db:
        trace = db.query(QueryTrace).one()
        assert trace.is_fallback and trace.retry_count == 2
        assert trace.prompt_tokens == 80 and trace.completion_tokens == 24
    saved = application.client.get(f"/conversations/{conversation}/messages", headers=application.headers["owner"])
    assert saved.json()[-1]["content"] == FALLBACK_MESSAGE
