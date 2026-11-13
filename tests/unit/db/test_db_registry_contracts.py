"""Check document revisions and cache-version invalidation against real SQLite."""
from unittest.mock import Mock


def test_registry_revisions_invalidate_hash_and_alias_deletion_covers_file(database):
    module = database.registry
    registry = module.DocumentRegistry(database.session)
    assert module.get_doc_version_hash() == ""
    registry.upsert("Policy", "file-1", 10)
    first_hash = module.get_doc_version_hash()
    assert len(first_hash) == 64 and module.get_doc_version_hash() == first_hash
    first_ingested = registry.list_all()[0].ingested_at
    registry.upsert("Policy", "file-1", 12)
    row = registry.list_all()[0]
    assert row.version == 2 and row.chunk_count == 12 and row.ingested_at == first_ingested
    assert module.get_doc_version_hash() != first_hash
    registry.upsert("Alias", "file-1", 12)
    registry.upsert("Other", "file-2", 5)
    assert [row.logical_name for row in registry.list_all()] == ["Alias", "Other", "Policy"]
    before_delete = module.get_doc_version_hash()
    assert registry.delete("file-1")
    assert [row.logical_name for row in registry.list_all()] == ["Other"]
    assert module.get_doc_version_hash() != before_delete
    assert not registry.delete("unknown")
    assert registry.delete("file-2") and module.get_doc_version_hash() == ""


def test_registry_lookup_failure_disables_hash_and_closes_session(database, monkeypatch):
    module = database.registry
    failed_session = Mock()
    monkeypatch.setattr(module, "SessionLocal", Mock(return_value=failed_session))
    monkeypatch.setattr(module.DocumentRegistry, "list_all", Mock(side_effect=RuntimeError("database unavailable")))
    assert module.get_doc_version_hash() == ""
    failed_session.close.assert_called_once()
    assert module._dirty
