"""Use a fresh temporary SQLite file and the application's real table definitions."""
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker


@pytest.fixture
def database(tmp_path, monkeypatch):
    import db.session as sessions
    import db.conversation_store as conversations
    import db.document_registry as registry

    engine = create_engine(f"sqlite:///{tmp_path / 'test.db'}", connect_args={"check_same_thread": False})
    event.listen(engine, "connect", sessions._enable_foreign_keys)
    factory = sessionmaker(bind=engine, autocommit=False, autoflush=False)
    monkeypatch.setattr(sessions, "engine", engine)
    monkeypatch.setattr(sessions, "SessionLocal", factory)
    monkeypatch.setattr(conversations, "SessionLocal", factory)
    monkeypatch.setattr(registry, "SessionLocal", factory)
    monkeypatch.setattr(registry, "_dirty", True)
    monkeypatch.setattr(registry, "_cached_hash", "")
    sessions.create_tables()
    db = factory()
    try:
        yield SimpleNamespace(session=db, factory=factory, engine=engine, registry=registry, conversations=conversations)
    finally:
        db.close()
        engine.dispose()
