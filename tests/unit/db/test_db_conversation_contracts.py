"""Protect ownership, message order, atomic exchanges and scoped history."""
import json

import pytest
from sqlalchemy.exc import IntegrityError

from db import repository as repo
from db.models import Message
from generation.schemas import Citation


def test_conversation_ownership_and_deletion_cascade(database):
    db = database.session
    conversation = repo.create_conversation(db, "session", "Policy", "owner")
    conversation_id = conversation.id
    repo.save_conversation_turn(db, conversation_id, "question", "answer", "[]", "pass")
    assert repo.get_conversation(db, conversation_id, "owner") is not None
    assert repo.get_conversation(db, conversation_id, "other") is None
    assert not repo.delete_conversation(db, conversation_id, "other")
    assert repo.delete_conversation(db, conversation_id, "owner")
    assert repo.get_conversation(db, conversation_id) is None
    assert db.query(Message).count() == 0


def test_recent_messages_use_sequence_order_even_with_equal_timestamps(database, monkeypatch):
    db = database.session
    monkeypatch.setattr(repo, "_utcnow", lambda: "2026-01-01T00:00:00+00:00")
    conversation = repo.create_conversation(db, "session")
    for i in range(3):
        repo.save_conversation_turn(db, conversation.id, f"q{i}", f"a{i}", "[]", "pass")
    messages = repo.get_recent_messages(db, conversation.id, limit=4)
    assert [(m.role, m.content) for m in messages] == [
        ("user", "q1"), ("assistant", "a1"), ("user", "q2"), ("assistant", "a2"),
    ]
    assert len({m.timestamp for m in messages}) == 1


def test_failed_exchange_does_not_leave_a_committed_user_message(database):
    db = database.session
    conversation = repo.create_conversation(db, "session")
    conversation_id = conversation.id
    # A NULL assistant body violates the table constraint after the user row is flushed.
    with pytest.raises(IntegrityError):
        repo.save_conversation_turn(db, conversation_id, "question", None, "[]", "pass")
    db.rollback()
    assert repo.get_recent_messages(db, conversation_id) == []
    assert repo.get_conversation(db, conversation_id) is not None


def test_missing_parent_cannot_receive_messages(database):
    db = database.session
    with pytest.raises(ValueError, match="does not exist"):
        repo.save_conversation_turn(db, "missing", "question", "answer", "[]", "pass")
    db.add(Message(id="orphan", conversation_id="missing", role="user", content="question", timestamp="now"))
    with pytest.raises(IntegrityError):
        db.commit()
    db.rollback()
    assert db.query(Message).count() == 0


def test_conversation_adapter_roundtrip_restores_scope_and_bounds_history(database, monkeypatch):
    db = database.session
    conversation = repo.create_conversation(db, "session", "Policy")
    monkeypatch.setattr(database.conversations, "CONVERSATION_HISTORY_WINDOW", 1)
    adapter = database.conversations.SQLiteConversationStore()
    citation = Citation(index=1, chunk_id="chunk", doc_name="Policy", section="Leave", page_no=3, excerpt="rule")
    adapter.save_turn(conversation.id, "first question", "first answer", [], "neutral")
    adapter.save_turn(conversation.id, "latest question", "latest answer [1].", [citation], "pass", "test-model")
    history, scope = adapter.load_history(conversation.id)
    assert scope == "Policy"
    assert history == [{"role": "user", "content": "latest question"}, {"role": "assistant", "content": "latest answer [1]."}]
    assistant = repo.get_recent_messages(db, conversation.id)[-1]
    assert json.loads(assistant.citations_json) == [citation.model_dump()]
    assert assistant.model_used == "test-model" and assistant.verify_verdict == "pass"
    assert db.query(Message).count() == 4
    with pytest.raises(database.conversations.ConversationNotFoundError):
        adapter.load_history("missing")
