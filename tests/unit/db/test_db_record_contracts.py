"""Check credentials, job outcomes and operational records remain persisted."""
import pytest
from sqlalchemy import inspect

from db import repository as repo
from db.models import QueryTrace


def test_startup_creates_tables_without_removing_existing_data(database):
    import db.session as sessions
    repo.create_api_key(database.session, "stored-hash", "user")
    sessions.create_tables()
    assert set(inspect(database.engine).get_table_names()) == {
        "conversations", "messages", "api_keys", "document_registry", "ingestion_jobs", "query_traces",
    }
    assert repo.verify_api_key(database.session, "stored-hash") == "user"


@pytest.mark.parametrize("role", ["user", "admin"])
def test_api_key_hash_resolves_role_and_unknown_hash_is_rejected(database, role):
    repo.create_api_key(database.session, "token-hash", role)
    with database.factory() as other_session:
        assert repo.verify_api_key(other_session, "token-hash") == role
        assert repo.verify_api_key(other_session, "unknown") is None


@pytest.mark.parametrize("outcome", ["complete", "failed"])
def test_ingestion_job_records_terminal_outcome(database, outcome):
    db = database.session
    job = repo.create_ingestion_job(db, "job-1", "Policy")
    assert job.status == "queued" and job.completed_at is None
    processing = repo.update_ingestion_job(db, "job-1", "processing")
    assert processing.completed_at is None
    fields = {"doc_id": "file-1", "chunk_count": 0} if outcome == "complete" else {"error_message": "embedding unavailable"}
    repo.update_ingestion_job(db, "job-1", outcome, **fields)
    with database.factory() as other_session:
        saved = repo.get_ingestion_job(other_session, "job-1")
        assert saved.status == outcome and saved.completed_at is not None
        for field, expected in fields.items():
            assert getattr(saved, field) == expected
    assert repo.update_ingestion_job(db, "missing", "failed") is None


def test_query_trace_preserves_separate_generation_rewrite_and_agent_usage(database):
    fields = dict(
        query="follow-up", rewritten_query="standalone question", correlation_id="request",
        route="cloud", rewrite_route="cloud", cache_hit=False, model_used="test-model",
        verify_verdict="pass", retry_count=1, agent_active=True, agent_planning_tokens=75,
        agent_ms=200, generation_ms=500, rewrite_ms=100, total_ms=1000,
        prompt_tokens=300, completion_tokens=40, rewrite_prompt_tokens=50,
        rewrite_completion_tokens=10, doc_version_hash="revision", citation_count=2,
    )
    repo.save_query_trace(database.session, **fields)
    with database.factory() as other_session:
        saved = other_session.query(QueryTrace).one()
        for field, expected in fields.items():
            assert getattr(saved, field) == expected
        assert saved.id and saved.created_at
