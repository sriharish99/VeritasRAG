"""Unauthenticated dependency status for local monitoring and container checks."""
import httpx
from fastapi import APIRouter, Depends, Request

from api.dependencies import get_vector_store
from api.schemas import HealthResponse
from config.settings import get_settings
from ingestion.vector_store import VectorStore

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health(
    request: Request,
    vector_store: VectorStore = Depends(get_vector_store),
) -> HealthResponse:
    """Report dependency reachability and whether a keyword index is loaded.

    A degraded dependency is represented in the body; this route still returns HTTP 200.
    Model availability and answer quality are not established by this probe.
    """
    settings = get_settings()

    qdrant_ok = False
    try:
        vector_store._client.get_collections()
        qdrant_ok = True
    except Exception:
        pass

    ollama_ok = False
    try:
        with httpx.Client(timeout=5.0) as client:
            resp = client.get(f"{settings.ollama_base_url}/api/version")
            resp.raise_for_status()
            ollama_ok = True
    except Exception:
        pass

    bm25 = getattr(request.app.state, "bm25_index", None)
    bm25_loaded = bool(bm25 and getattr(bm25, "is_ready", False))

    return HealthResponse(
        status="ok" if (qdrant_ok and ollama_ok) else "degraded",
        qdrant=qdrant_ok,
        ollama=ollama_ok,
        bm25_loaded=bm25_loaded,
    )
