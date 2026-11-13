"""Map logical document names to file identities and ingestion revisions.

Successful writes invalidate a process-local corpus hash used by semantic caching.
Invalidation is local to this process; independent workers do not share the flag.
"""
import hashlib
import json
import threading
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy.orm import Session

from db.models import DocumentRegistry as _DocRegistryModel
from db.session import SessionLocal


# Serialize local hash recomputation and invalidation.
_lock: threading.Lock = threading.Lock()
_dirty: bool = True
_cached_hash: str = ""


def _mark_dirty() -> None:
    global _dirty
    with _lock:
        _dirty = True


def get_doc_version_hash() -> str:
    """Hash document names, file IDs, and revisions in deterministic order.

    Reuse the value until a registry write marks it dirty. Return an empty hash for an
    empty corpus or database lookup failure so cache callers can skip reads and writes.
    """
    global _dirty, _cached_hash
    with _lock:
        if not _dirty:
            return _cached_hash

        db = SessionLocal()
        try:
            documents = DocumentRegistry(db).list_all()
            revisions = sorted(
                (row.logical_name, row.doc_id, row.version) for row in documents
            )
        except Exception:
            return ""
        finally:
            db.close()

        if not revisions:
            _cached_hash = ""
            _dirty = False
            return ""

        raw = json.dumps(revisions, separators=(",", ":")).encode("utf-8")
        _cached_hash = hashlib.sha256(raw).hexdigest()
        _dirty = False
        return _cached_hash


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


class DocumentRegistry:
    """Manage logical document records and invalidate the local corpus hash after commits."""

    def __init__(self, db: Session) -> None:
        self._db = db

    def upsert(
        self,
        logical_name: str,
        doc_id: str,
        chunk_count: Optional[int] = None,
    ) -> None:
        """Insert a logical document or update its file identity and increment the ingestion revision."""
        now = _utcnow()
        row = (
            self._db.query(_DocRegistryModel)
            .filter(_DocRegistryModel.logical_name == logical_name)
            .first()
        )
        if row is None:
            row = _DocRegistryModel(
                logical_name=logical_name,
                doc_id=doc_id,
                version=1,
                chunk_count=chunk_count,
                ingested_at=now,
                updated_at=now,
            )
            self._db.add(row)
        else:
            row.doc_id = doc_id
            row.version += 1
            row.chunk_count = chunk_count
            row.updated_at = now
        self._db.commit()
        _mark_dirty()

    def delete(self, doc_id: str) -> bool:
        """Delete every logical name sharing this file identity and invalidate the corpus hash.

        Vector and keyword deletion also operate on file identity, so registry removal
        must cover all aliases of the same uploaded content.
        """
        rows = (
            self._db.query(_DocRegistryModel)
            .filter(_DocRegistryModel.doc_id == doc_id)
            .all()
        )
        if not rows:
            return False
        for row in rows:
            self._db.delete(row)
        self._db.commit()
        _mark_dirty()
        return True

    def list_all(self) -> List[_DocRegistryModel]:
        """List document records by logical name for corpus hashing and administrative views."""
        return (
            self._db.query(_DocRegistryModel)
            .order_by(_DocRegistryModel.logical_name)
            .all()
        )
