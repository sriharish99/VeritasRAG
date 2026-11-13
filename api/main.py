"""Application startup, shared resources, middleware, and route registration."""


# Import the ML runtime before constructing shared network clients.
import sentence_transformers  # noqa: F401

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from observability.structured_logger import get_logger

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialise shared stores, model resources, persistence, and the compiled graph.

    Core startup failures prevent serving requests. Entity extraction, scheduled cache
    cleanup, and external tracing are optional and log setup failures instead.
    Publish shared resources on application state before accepting requests.
    """

    logger.info("startup_loading_ml_models")
    from retrieval.reranker import warmup as reranker_warmup

    reranker_warmup()
    logger.info("startup_reranker_ready")

    from config.settings import get_settings
    from ingestion.vector_store import VectorStore

    settings = get_settings()
    try:
        from observability.langsmith_tracer import setup_langsmith_tracing
        setup_langsmith_tracing(settings)
    except Exception as exc:
        logger.warning("startup_langsmith_unavailable", extra={"error": str(exc)})

    vector_store = VectorStore(host=settings.qdrant_host, port=settings.qdrant_port)
    vector_store.create_collections()
    vector_store.create_payload_indexes()
    logger.info("startup_qdrant_ready")

    from db.session import create_tables
    create_tables()
    logger.info("startup_sqlite_ready")

    from ingestion.bm25_index import BM25Index

    bm25_index = BM25Index()
    bm25_path = Path(settings.bm25_index_path)
    bm25_path.parent.mkdir(parents=True, exist_ok=True)
    loaded = bm25_index.load(bm25_path)
    if loaded:
        logger.info("startup_bm25_ready", extra={"chunks": bm25_index.corpus_size})
    else:
        logger.warning(
            "startup_bm25_not_found",
            extra={"path": str(bm25_path), "note": "ingest documents before querying"},
        )

    # Routing and PII screening share one language-model instance when available.
    nlp = None
    try:
        from ingestion.pii_shield import get_nlp_model
        nlp = get_nlp_model()
        logger.info("startup_spacy_ready")
    except Exception as exc:
        logger.warning("startup_spacy_unavailable", extra={"error": str(exc)})

    from db.conversation_store import SQLiteConversationStore
    from pipeline.cache import SemCache
    from pipeline.graph import build_graph
    from verification.citation_verifier import CitationVerifier

    conversation_store = SQLiteConversationStore()
    sem_cache = SemCache(vector_store)
    citation_verifier = CitationVerifier()

    pipeline_graph = build_graph(
        vector_store=vector_store,
        bm25_index=bm25_index,
        sem_cache=sem_cache,
        citation_verifier=citation_verifier,
        nlp=nlp,
        conversation_store=conversation_store,
    )
    logger.info("startup_pipeline_ready")

    scheduler = None
    try:
        from apscheduler.schedulers.asyncio import AsyncIOScheduler
        from pipeline.cache import purge_expired_cache_entries

        scheduler = AsyncIOScheduler()
        scheduler.add_job(
            purge_expired_cache_entries,
            "cron",
            hour=2,
            minute=0,
            args=[vector_store],
            id="nightly_cache_purge",
            replace_existing=True,
        )
        scheduler.start()
        logger.info("startup_scheduler_ready")
    except Exception as exc:
        scheduler = None
        logger.warning("startup_scheduler_unavailable", extra={"error": str(exc)})

    app.state.vector_store = vector_store
    app.state.bm25_index = bm25_index
    app.state.sem_cache = sem_cache
    app.state.pipeline_graph = pipeline_graph
    app.state.conversation_store = conversation_store

    logger.info("startup_complete")
    try:
        yield
    finally:
        if scheduler is not None and scheduler.running:
            scheduler.shutdown(wait=False)
        logger.info("shutdown_complete")


app = FastAPI(
    title="VeritasRAG",
    description="Enterprise HR Policy RAG — grounded answers with citations, citation verification, and semantic caching.",
    version="1.0.0",
    lifespan=lifespan,
)

from config.settings import get_settings as _get_settings

_settings = _get_settings()
_cors_origins = _settings.cors_origins


# Browser requests use bearer headers; cookie-based credential mode is disabled.
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

from api.middleware import CorrelationIdMiddleware, RequestLoggingMiddleware

# Correlation middleware wraps request logging so handlers can reuse its identifier.
app.add_middleware(RequestLoggingMiddleware)
app.add_middleware(CorrelationIdMiddleware)

from api.routers import identity, admin, admin_config, conversations, health, ingest, metrics, query, traces

app.include_router(identity.router, tags=["auth"])
app.include_router(health.router, tags=["health"])
app.include_router(query.router, tags=["query"])
app.include_router(conversations.router, tags=["conversations"])
app.include_router(ingest.router, tags=["ingest"])
app.include_router(admin.router, tags=["admin"])
app.include_router(admin_config.router, tags=["admin"])
app.include_router(metrics.router, tags=["metrics"])
app.include_router(traces.router, tags=["traces"])
