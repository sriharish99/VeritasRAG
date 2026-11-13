"""Admin document ingestion, job polling, deletion, and keyword-index maintenance.

Uploads are copied to temporary files before a daemon thread starts ingestion.
Background jobs use their own database sessions. Corpus writes are serialised within
the process. SQLite, vector storage and the keyword index remain separate stores;
these operations are not one transaction.
"""
import tempfile
import uuid
from pathlib import Path
from threading import Lock, Thread
from typing import List

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from sqlalchemy.orm import Session

from api.dependencies import get_bm25_index, get_db, get_sem_cache, get_vector_store
from api.schemas import DocumentListItem, IngestResponse, JobStatusResponse
from auth.bearer import require_admin
from config.constants import COLLECTION_HR_POLICIES
from db.document_registry import DocumentRegistry
from db.repository import create_ingestion_job, get_ingestion_job, update_ingestion_job
from db.session import SessionLocal
from ingestion.bm25_index import BM25Index
from ingestion.pipeline import ingest_document
from ingestion.vector_store import VectorStore
from observability.structured_logger import get_logger
from pipeline.cache import SemCache
from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue

router = APIRouter(prefix="/admin")
logger = get_logger(__name__)

_ALLOWED_EXTENSIONS = {".pdf", ".html", ".htm", ".txt"}
_MAX_UPLOAD_BYTES = 50 * 1024 * 1024

# All API corpus writes share one lock; background jobs wait before entering processing.
_CORPUS_LOCK = Lock()


def _bm25_path() -> Path:
    """Resolve the configured keyword-index path at call time."""
    from config.settings import get_settings
    return Path(get_settings().bm25_index_path)


def _run_ingest_job(
    job_id: str,
    file_path: str,
    doc_name: str,
    vector_store: VectorStore,
    bm25_index: BM25Index,
) -> None:
    """Run ingestion, publish the document revision, and update the job record.

    Use a separate session to attempt failure reporting after a transaction error.
    Clean up the temporary upload on exit. Process termination can interrupt daemon
    work, so a queued or processing status is not proof a worker remains active.
    """
    db = SessionLocal()
    try:
        with _CORPUS_LOCK:
            update_ingestion_job(db, job_id, "processing")
            result = ingest_document(
                file_path=file_path,
                doc_name=doc_name,
                vector_store=vector_store,
                bm25_index=bm25_index,
            )

            if result.chunks_created == 0:
                raise ValueError(
                    f"Ingestion produced 0 chunks for '{doc_name}'. "
                    "File may be empty, corrupt, or unsupported."
                )

            registry = DocumentRegistry(db)
            registry.upsert(doc_name, result.doc_id, result.chunks_created)
            update_ingestion_job(
                db, job_id, "complete",
                doc_id=result.doc_id,
                chunk_count=result.chunks_created,
            )
            logger.info(
                "ingest_job_complete",
                extra={"job_id": job_id, "doc_id": result.doc_id, "chunks": result.chunks_created},
            )

    except Exception as exc:
        try:
            db.rollback()
        except Exception:
            pass
        db.close()

        # Failure reporting uses a fresh session rather than the failed transaction.
        fail_db = SessionLocal()
        try:
            logger.error("ingest_job_failed", extra={"job_id": job_id, "error": str(exc)})
            update_ingestion_job(fail_db, job_id, "failed", error_message=str(exc))
        except Exception as fail_exc:
            logger.error("ingest_job_status_update_failed", extra={"job_id": job_id, "error": str(fail_exc)})
        finally:
            fail_db.close()
        return
    finally:
        try:
            db.close()
        except Exception:
            pass
        Path(file_path).unlink(missing_ok=True)


@router.post("/ingest", response_model=IngestResponse, status_code=202)
def ingest(
    file: UploadFile = File(...),
    doc_name: str = Form(...),
    vector_store: VectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
    db: Session = Depends(get_db),
    _role: str = Depends(require_admin),
) -> IngestResponse:
    """Copy a supported upload and return its background job ID after starting the worker."""
    doc_name = doc_name.strip()
    if not doc_name:
        raise HTTPException(status_code=422, detail="doc_name must not be empty.")

    suffix = Path(file.filename or "upload").suffix.lower()
    if suffix not in _ALLOWED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{suffix}'. Allowed: {_ALLOWED_EXTENSIONS}",
        )

    job_id = str(uuid.uuid4())

    # Bounded reads avoid loading the full upload into application memory.
    tmp_path: str = ""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix, prefix=f"ingest_{job_id}_") as tmp:
            tmp_path = tmp.name
            total = 0
            while True:
                chunk = file.file.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > _MAX_UPLOAD_BYTES:
                    raise HTTPException(
                        status_code=413,
                        detail=f"Upload exceeds {_MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.",
                    )
                tmp.write(chunk)
    except HTTPException:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)
        raise
    except Exception as exc:
        if tmp_path:
            Path(tmp_path).unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to save upload: {exc}")

    try:
        create_ingestion_job(db, job_id, doc_name)
    except Exception as exc:
        Path(tmp_path).unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"Failed to create job record: {exc}")

    logger.info("ingest_job_queued", extra={"job_id": job_id, "doc_name": doc_name})

    try:
        Thread(
            target=_run_ingest_job,
            args=(job_id, tmp_path, doc_name, vector_store, bm25_index),
            daemon=True,
        ).start()
    except Exception as exc:
        Path(tmp_path).unlink(missing_ok=True)
        try:
            db.rollback()
            update_ingestion_job(
                db, job_id, "failed", error_message="Failed to start ingestion worker."
            )
        except Exception as status_exc:
            logger.error(
                "ingest_job_status_update_failed",
                extra={"job_id": job_id, "error": str(status_exc)},
            )
        raise HTTPException(status_code=500, detail=f"Failed to start ingest job: {exc}")

    return IngestResponse(job_id=job_id, doc_name=doc_name, status="queued")


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
def get_job(
    job_id: str,
    db: Session = Depends(get_db),
    _role: str = Depends(require_admin),
) -> JobStatusResponse:
    """Read persisted job state or return not found."""
    job = get_ingestion_job(db, job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Job {job_id!r} not found.")
    return JobStatusResponse(
        job_id=job.job_id,
        doc_name=job.doc_name,
        status=job.status,
        doc_id=job.doc_id,
        chunk_count=job.chunk_count,
        error_message=job.error_message,
        created_at=job.created_at,
        completed_at=job.completed_at,
    )


@router.get("/documents", response_model=List[DocumentListItem])
def list_documents(
    db: Session = Depends(get_db),
    _role: str = Depends(require_admin),
) -> List[DocumentListItem]:
    """List document metadata from the registry rather than temporary upload files."""
    rows = DocumentRegistry(db).list_all()
    return [
        DocumentListItem(
            doc_id=r.doc_id,
            doc_name=r.logical_name,
            chunk_count=r.chunk_count,
            ingested_at=r.ingested_at,
            version=r.version,
        )
        for r in rows
    ]


@router.delete("/documents/{doc_id}")
def delete_document(
    doc_id: str,
    vector_store: VectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
    sem_cache: SemCache = Depends(get_sem_cache),
    db: Session = Depends(get_db),
    _role: str = Depends(require_admin),
) -> dict:
    """Delete all names and indexed chunks sharing the requested file identity.

    Check existence before modifying stores. Clear cached answers as additional
    maintenance; corpus revisions also prevent stale reuse. A keyword-index save
    failure requires administrative rebuild because earlier deletions remain applied.
    """
    with _CORPUS_LOCK:
        registry = DocumentRegistry(db)

        all_docs = registry.list_all()
        if not any(d.doc_id == doc_id for d in all_docs):
            raise HTTPException(status_code=404, detail=f"Document {doc_id!r} not found.")

        vector_store._client.delete(
            collection_name=COLLECTION_HR_POLICIES,
            points_selector=FilterSelector(
                filter=Filter(must=[FieldCondition(key="doc_id", match=MatchValue(value=doc_id))])
            ),
        )
        logger.info("document_chunks_deleted", extra={"doc_id": doc_id})

        registry.delete(doc_id)

        try:
            sem_cache.clear_all()
            logger.info("semantic_cache_cleared_on_delete", extra={"doc_id": doc_id})
        except Exception as exc:
            logger.warning(
                "semantic_cache_clear_failed_on_delete",
                extra={"doc_id": doc_id, "error": str(exc)},
            )

        removed = bm25_index.remove_doc(doc_id)
        logger.info("bm25_doc_removed", extra={"doc_id": doc_id, "removed": removed})

        try:
            bm25_index.save(_bm25_path())
        except Exception as exc:
            logger.error("bm25_save_failed_after_delete", extra={"doc_id": doc_id, "error": str(exc)})
            raise HTTPException(
                status_code=500,
                detail=(
                    f"Document {doc_id!r} was removed from Qdrant and the registry, "
                    f"but the BM25 index could not be saved: {exc}. "
                    "Call POST /admin/bm25/rebuild to persist the in-memory index."
                ),
            )

        return {"deleted": True}


@router.post("/bm25/rebuild")
def rebuild_bm25(
    vector_store: VectorStore = Depends(get_vector_store),
    bm25_index: BM25Index = Depends(get_bm25_index),
    _role: str = Depends(require_admin),
) -> dict:
    """Rebuild and persist the keyword index from the current vector-store payloads."""
    with _CORPUS_LOCK:
        from ingestion.schemas import DocumentChunk

        chunks: list = []
        offset = None
        while True:
            points, offset = vector_store._client.scroll(
                collection_name=COLLECTION_HR_POLICIES,
                limit=500,
                with_payload=True,
                with_vectors=False,
                offset=offset,
            )
            for p in points:
                pl = p.payload or {}
                chunks.append(
                    DocumentChunk(
                        chunk_id=str(p.id),
                        text=pl.get("text", ""),
                        doc_id=pl.get("doc_id", ""),
                        doc_name=pl.get("doc_name", ""),
                        section=pl.get("section", ""),

                        page_no=int(pl.get("page_no") or 0),
                        contextual_header=pl.get("contextual_header", ""),
                    )
                )
            if offset is None:
                break

        bm25_index.build(chunks)
        bm25_index.save(_bm25_path())
        logger.info("bm25_rebuilt", extra={"chunk_count": len(chunks)})
        return {"rebuilt": True, "chunk_count": len(chunks)}
