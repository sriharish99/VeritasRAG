"""HTTP contract tests using real routers with isolated service dependencies."""
import hashlib
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def api_client(monkeypatch, tmp_path):
    # Upload-route imports need tokenizer assets; no real extraction runs in this suite.
    from tokenizers import Tokenizer, models
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    asset = tmp_path / "tokenizer.json"
    tokenizer.save(str(asset))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", Mock(return_value=str(asset)))

    from api import dependencies
    from api.middleware import CorrelationIdMiddleware
    from api.routers import admin, admin_config, conversations, identity, ingest, metrics, query, traces
    from auth import bearer

    app = FastAPI()  # Production lifespan/model loading is outside these router tests.
    for module in (admin, admin_config, conversations, identity, ingest, metrics, query, traces):
        app.include_router(module.router)
    app.add_middleware(CorrelationIdMiddleware)
    db, vector, bm25, cache = Mock(), Mock(), Mock(), Mock()
    graph = Mock()
    graph.ainvoke = AsyncMock(return_value={"final_response": {
        "answer": "Policy answer.", "citations": [], "model_used": "test-model",
        "verify_verdict": "pass", "cache_hit": False,
    }})
    def provide(resource):
        def dependency():
            return resource
        return dependency

    for dependency, resource in (
        (dependencies.get_db, db), (dependencies.get_vector_store, vector),
        (dependencies.get_bm25_index, bm25), (dependencies.get_sem_cache, cache),
        (dependencies.get_pipeline_graph, graph),
    ):
        app.dependency_overrides[dependency] = provide(resource)
    app.state.conversation_store = None

    tokens = {"user": "vr_" + "1" * 32, "admin": "vr_" + "2" * 32}
    roles = {hashlib.sha256(token.encode()).hexdigest(): role for role, token in tokens.items()}
    monkeypatch.setattr(bearer, "verify_api_key", lambda db, hashed: roles.get(hashed))
    monkeypatch.setattr(admin_config, "_runtime_config", {})
    monkeypatch.setattr(admin_config, "get_settings", lambda: SimpleNamespace(rewrite_backend_default="cloud"))
    monkeypatch.setattr("db.repository.save_query_trace", Mock())
    monkeypatch.setattr("pipeline.cache.get_doc_version_hash", lambda: "revision")
    with TestClient(app) as client:
        yield SimpleNamespace(
            client=client, app=app, graph=graph, db=db, vector=vector, bm25=bm25, cache=cache,
            headers={role: {"Authorization": f"Bearer {token}"} for role, token in tokens.items()},
            modules=SimpleNamespace(query=query, conversations=conversations, ingest=ingest),
        )
