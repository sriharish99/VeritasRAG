"""Real local stores and graph wiring with deterministic model/extraction boundaries."""
import hashlib
import importlib
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker
from tokenizers import Tokenizer, models, pre_tokenizers


@pytest.fixture
def application(tmp_path, monkeypatch):
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    asset = tmp_path / "tokenizer.json"
    tokenizer.save(str(asset))
    monkeypatch.setattr("huggingface_hub.hf_hub_download", Mock(return_value=str(asset)))
    counter = SimpleNamespace(encode=lambda text, **kwargs: text.split())
    monkeypatch.setattr("tiktoken.get_encoding", Mock(return_value=counter))

    import db.session as sessions
    import db.repository as repository
    import db.conversation_store as conversations
    import db.document_registry as registry
    from ingestion import chunker, pipeline as ingestion
    from ingestion.bm25_index import BM25Index
    from ingestion import vector_store
    from ingestion.schemas import ParsedPage
    from observability.trace_store import TraceStore
    from pipeline.cache import SemCache
    from pipeline.graph import build_graph
    from verification.citation_verifier import CitationVerifier

    # Patch module-held counters too, so collection order cannot select another fixture's counter.
    for name in ("generation.generator", "generation.prompts", "pipeline.nodes.query_rewrite_node",
                 "pipeline.nodes.repair_node", "retrieval.pipeline"):
        monkeypatch.setattr(importlib.import_module(name), "_TOKENIZER", counter)
    monkeypatch.setattr(chunker, "_nomic_tokenizer", tokenizer)

    engine = create_engine(f"sqlite:///{tmp_path / 'application.db'}", connect_args={"check_same_thread": False})
    event.listen(engine, "connect", sessions._enable_foreign_keys)
    factory = sessionmaker(bind=engine, autoflush=False)
    monkeypatch.setattr(sessions, "engine", engine)
    for module in (sessions, conversations, registry):
        monkeypatch.setattr(module, "SessionLocal", factory)
    monkeypatch.setattr(registry, "_dirty", True)
    monkeypatch.setattr(registry, "_cached_hash", "")
    monkeypatch.setattr(TraceStore, "_instance", TraceStore())
    sessions.create_tables()

    local_vectors = QdrantClient(":memory:")
    monkeypatch.setattr(vector_store, "QdrantClient", lambda **kwargs: local_vectors)
    vectors = vector_store.VectorStore("unused", 6333)
    vectors.create_collections()
    keywords = BM25Index()
    index_path = tmp_path / "bm25.pkl"
    monkeypatch.setattr(ingestion, "get_settings", lambda: SimpleNamespace(bm25_index_path=str(index_path)))
    monkeypatch.setattr(ingestion.UnstructuredParser, "parse", lambda self, path: [ParsedPage(text=open_text(path), page_no=1)])

    def embedding(text):
        vector = [0.0] * 768
        position = 1 if "pension" in text.lower() else 2 if "travel" in text.lower() else 0
        vector[position] = 1.0
        return vector

    monkeypatch.setattr(ingestion, "embed_batch", lambda texts: [embedding(text) for text in texts])
    monkeypatch.setattr("retrieval.dense_retriever.embed_text", embedding)
    monkeypatch.setattr("retrieval.reranker._get_model", lambda: SimpleNamespace(predict=lambda pairs: [4.0 - i for i in range(len(pairs))]))
    # Routing is covered separately; fix the backend here to exercise offline model adapters.
    monkeypatch.setattr("pipeline.router.DeterministicRouter.route", lambda self, signals: True)
    from generation.clients import ollama_client
    complete = Mock(return_value=("The entitlement is 15 days [1].", 40, 12, False))
    monkeypatch.setattr(ollama_client.OllamaClient, "complete", complete)
    monkeypatch.setattr(ollama_client, "get_settings", lambda: SimpleNamespace(ollama_model="test-local"))

    def ingest(name, text):
        path = tmp_path / f"{name}.txt"
        path.write_text(text, encoding="utf-8")
        result = ingestion.ingest_document(str(path), name, vectors, keywords)
        with factory() as db:
            registry.DocumentRegistry(db).upsert(name, result.doc_id, result.chunks_created)
        return result

    from api import dependencies
    from api.middleware import CorrelationIdMiddleware
    from api.routers import admin_config, conversations as conversation_routes, query
    monkeypatch.setattr(admin_config, "_runtime_config", {"rewrite_backend": "local"})
    monkeypatch.setattr(admin_config, "get_settings", lambda: SimpleNamespace(rewrite_backend_default="local"))
    store = conversations.SQLiteConversationStore()
    graph = build_graph(vectors, keywords, SemCache(vectors), CitationVerifier(), conversation_store=store)
    app = FastAPI()
    app.include_router(conversation_routes.router)
    app.include_router(query.router)
    app.add_middleware(CorrelationIdMiddleware)
    app.state.pipeline_graph = graph
    app.state.conversation_store = store

    def get_db():
        with factory() as db:
            yield db

    app.dependency_overrides[dependencies.get_db] = get_db
    headers = {}
    with factory() as db:
        for name, suffix in (("owner", "1"), ("other", "2")):
            token = "vr_" + suffix * 32
            repository.create_api_key(db, hashlib.sha256(token.encode()).hexdigest(), "user")
            headers[name] = {"Authorization": f"Bearer {token}"}

    try:
        with TestClient(app) as client:
            yield SimpleNamespace(
                client=client, headers=headers, ingest=ingest, vectors=vectors,
                keywords=keywords, index_path=index_path, factory=factory, complete=complete,
            )
    finally:
        local_vectors.close()
        engine.dispose()


def open_text(path):
    from pathlib import Path
    return Path(path).read_text(encoding="utf-8")
