"""Admin-only service status and semantic-cache maintenance."""
import httpx
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from api.dependencies import get_bm25_index, get_db, get_sem_cache, get_vector_store
from api.schemas import AdminStatusResponse
from auth.bearer import require_admin
from config.constants import COLLECTION_SEMANTIC_CACHE
from config.settings import get_settings
from db.document_registry import DocumentRegistry
from ingestion.bm25_index import BM25Index
from ingestion.vector_store import VectorStore
from observability.structured_logger import get_logger
from pipeline.cache import SemCache

router = APIRouter(prefix="/admin")
logger = get_logger(__name__)


@router.get("/status", response_model=AdminStatusResponse)
def admin_status(
    vector_store: VectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
    db: Session = Depends(get_db),
    _role: str = Depends(require_admin),
) -> AdminStatusResponse:
    """Summarise dependency reachability, keyword-index readiness and registered documents."""
    settings = get_settings()

    qdrant_ok = False
    cache_entry_count = 0
    try:
        vector_store._client.get_collections()
        qdrant_ok = True
        cache_entry_count = vector_store._client.count(COLLECTION_SEMANTIC_CACHE).count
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

    bm25_loaded = bool(bm25_index and getattr(bm25_index, "is_ready", False))
    document_count = len(DocumentRegistry(db).list_all())

    return AdminStatusResponse(
        qdrant_ok=qdrant_ok,
        ollama_ok=ollama_ok,
        bm25_loaded=bm25_loaded,
        document_count=document_count,
        cache_entry_count=cache_entry_count,
    )


@router.delete("/cache")
def clear_cache(
    sem_cache: SemCache = Depends(get_sem_cache),
    _role: str = Depends(require_admin),
) -> dict:
    """Clear cached answers and recreate payload indexes; report maintenance failures."""
    try:
        sem_cache.clear_all()
    except Exception as exc:
        logger.error("admin_cache_clear_failed", extra={"error": str(exc)})
        raise HTTPException(status_code=500, detail=f"Cache clear failed: {exc}")
    logger.info("admin_cache_cleared")
    return {"deleted": True}
