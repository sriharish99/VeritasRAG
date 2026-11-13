"""Semantic answer caching with corpus-version and expiry checks.

Cache only passing citation-gate answers; this does not certify semantic correctness.
The caller must bypass cache reuse for document-scoped or unresolved queries.
An unavailable corpus version disables reads and writes.
"""
import time
from threading import Lock
from typing import List, Optional

from generation.schemas import Citation
from ingestion.vector_store import VectorStore
from observability.structured_logger import get_logger

logger = get_logger(__name__)

# Serialize collection recreation and scheduled cleanup within this process.
_CACHE_MAINTENANCE_LOCK = Lock()


def purge_expired_cache_entries(vector_store: VectorStore) -> None:
    """Delete expired cache points; maintenance errors are logged without escaping."""
    from config.constants import COLLECTION_SEMANTIC_CACHE
    from qdrant_client.models import FieldCondition, Filter, FilterSelector, Range

    try:
        now_ts = time.time()
        with _CACHE_MAINTENANCE_LOCK:
            vector_store._client.delete(
                collection_name=COLLECTION_SEMANTIC_CACHE,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="expires_at_ts",
                                range=Range(lt=now_ts),
                            )
                        ]
                    )
                ),
            )
        logger.info("cache_purge_complete", extra={"cutoff_ts": now_ts})
    except Exception as exc:
        logger.error("cache_purge_failed", extra={"error": str(exc)})


def get_doc_version_hash() -> str:
    """Read the registry's corpus revision hash, returning an empty value when unavailable."""
    try:
        from db.document_registry import get_doc_version_hash as _get
        return _get()
    except (ImportError, Exception):
        return ""


class CachedResponse:
    """Cached answer and citation metadata sufficient to assemble a response."""

    def __init__(
        self,
        answer: str,
        citations: List[Citation],
        model_used: str = "",
        verify_verdict: str = "",
    ) -> None:
        self.answer = answer
        self.citations = citations
        self.model_used = model_used
        self.verify_verdict = verify_verdict


class SemCache:
    """Validate cache payloads while delegating similarity, expiry and version checks to storage."""

    def __init__(self, vector_store: VectorStore) -> None:
        self._vs = vector_store

    def check(self, query_embedding: List[float]) -> Optional[CachedResponse]:
        """Return a cache hit with a passing verdict, answer, model and parseable citations.

        Unknown corpus versions and malformed citation records prevent reuse.
        """
        current_hash = get_doc_version_hash()
        if not current_hash:
            logger.info("cache_bypassed_no_corpus_version")
            return None

        hit = self._vs.search_cache(query_embedding, current_hash)
        if hit is None:
            return None

        payload = hit.payload or {}

        verify_verdict = payload.get("verify_verdict", "")
        if verify_verdict != "pass":
            logger.info(
                "cache_miss_non_pass_verdict",
                extra={"point_id": hit.id, "verdict": verify_verdict},
            )
            return None

        answer = payload.get("answer", "")
        if not answer:
            logger.info("cache_miss_empty_answer", extra={"point_id": hit.id})
            return None

        model = payload.get("model", "")
        if not model:
            logger.info("cache_miss_missing_model", extra={"point_id": hit.id})
            return None

        raw_citations = payload.get("citations", [])
        citations: List[Citation] = []
        for c in raw_citations:
            try:
                citations.append(Citation(**c))
            except Exception:
                logger.info(
                    "cache_miss_malformed_citation",
                    extra={"point_id": hit.id},
                )
                return None

        return CachedResponse(
            answer=answer,
            citations=citations,
            model_used=model,
            verify_verdict=verify_verdict,
        )

    def store(
        self,
        query_embedding: List[float],
        query_text: str,
        response: CachedResponse,
    ) -> bool:
        """Store a passing response under the same standalone question used for its embedding.

        Return True only after a write; return False for a non-passing verdict or
        unknown corpus version. Storage assigns expiry.
        """
        if response.verify_verdict != "pass":
            logger.warning(
                "cache_store_rejected_non_pass_verdict",
                extra={"verdict": response.verify_verdict},
            )
            return False

        doc_version_hash = get_doc_version_hash()
        if not doc_version_hash:
            logger.info("cache_write_skipped_no_corpus_version")
            return False

        self._vs.upsert_cache_entry(
            query_embedding=query_embedding,
            query_text=query_text,
            answer=response.answer,
            citations=[c.model_dump() for c in response.citations],
            model=response.model_used,
            verify_verdict=response.verify_verdict,
            doc_version_hash=doc_version_hash,
        )
        return True

    def clear_all(self) -> None:
        """Serialize cache recreation and index setup; propagate maintenance failures."""
        with _CACHE_MAINTENANCE_LOCK:
            self._vs.clear_semantic_cache()
            self._vs.create_payload_indexes()
        logger.info("semantic_cache_cleared")
