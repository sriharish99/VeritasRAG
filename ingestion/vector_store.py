"""Shared vector-store operations for document evidence and semantic answer caching."""
import uuid
from datetime import datetime, timedelta, timezone
from typing import List, Optional

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    HasIdCondition,
    MatchValue,
    PayloadSchemaType,
    PointStruct,
    Range,
    ScoredPoint,
    VectorParams,
)

from config.constants import (
    CACHE_THRESHOLD,
    CACHE_TTL_DAYS,
    COLLECTION_HR_POLICIES,
    COLLECTION_SEMANTIC_CACHE,
    EMBEDDING_DIM,
)
from ingestion.schemas import DocumentChunk
from observability.structured_logger import get_logger

logger = get_logger(__name__)


class VectorStore:
    """Reuse one client for collection management, retrieval, and cache operations."""

    def __init__(self, host: str, port: int) -> None:
        self._client = QdrantClient(host=host, port=port, timeout=30)
        logger.info("qdrant_connected", extra={"host": host, "port": port})

    def create_collections(self) -> None:
        """Create missing collections with the configured dimension and cosine distance.

        Existing collection configuration is not validated or migrated here.
        """
        existing = {c.name for c in self._client.get_collections().collections}
        for name in (COLLECTION_HR_POLICIES, COLLECTION_SEMANTIC_CACHE):
            if name not in existing:
                self._client.create_collection(
                    collection_name=name,
                    vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
                )
                logger.info("collection_created", extra={"collection": name})
            else:
                logger.info("collection_exists", extra={"collection": name})

    def create_payload_indexes(self) -> None:
        """Create cache payload indexes for corpus-version and expiry fields."""
        for field_name, schema in [
            ("doc_version_hash", PayloadSchemaType.KEYWORD),
            ("expires_at_ts", PayloadSchemaType.FLOAT),
        ]:
            self._client.create_payload_index(
                collection_name=COLLECTION_SEMANTIC_CACHE,
                field_name=field_name,
                field_schema=schema,
            )
        logger.info("payload_indexes_created", extra={"collection": COLLECTION_SEMANTIC_CACHE})

    def delete_doc_chunks(
        self, doc_name: str, preserve_chunk_ids: Optional[List[str]] = None
    ) -> None:
        """Delete document points except the supplied replacement chunk IDs.

        Replacement chunks must be stored successfully before obsolete points are removed.
        Without preserved IDs, all points for this document name are deleted.
        """
        filter_kwargs: dict = {
            "must": [FieldCondition(key="doc_name", match=MatchValue(value=doc_name))]
        }
        if preserve_chunk_ids:
            filter_kwargs["must_not"] = [
                HasIdCondition(has_id=preserve_chunk_ids)
            ]
        self._client.delete(
            collection_name=COLLECTION_HR_POLICIES,
            points_selector=FilterSelector(filter=Filter(**filter_kwargs)),
            wait=True,
        )
        logger.info(
            "doc_chunks_deleted",
            extra={"doc_name": doc_name, "preserved_chunks": len(preserve_chunk_ids or [])},
        )

    def store_chunks(self, chunks: List[DocumentChunk]) -> None:
        """Upsert embedded chunks with citation metadata; skip chunks lacking embeddings.

        Repeated point IDs overwrite existing points, so chunk identity must distinguish
        content that should remain independently retrievable.
        """
        points = [
            PointStruct(
                id=chunk.chunk_id,
                vector=chunk.embedding,
                payload={
                    "doc_id": chunk.doc_id,
                    "doc_name": chunk.doc_name,
                    "section": chunk.section,
                    "page_no": chunk.page_no,
                    "text": chunk.text,
                    "contextual_header": chunk.contextual_header,
                    "source_type": chunk.source_type,
                    "parser_type": chunk.parser_type,
                    "ingestion_timestamp": chunk.ingestion_timestamp.isoformat(),
                },
            )
            for chunk in chunks
            if chunk.embedding is not None
        ]

        if not points:
            logger.warning("store_chunks_skipped", extra={"reason": "no embeddings"})
            return

        self._client.upsert(collection_name=COLLECTION_HR_POLICIES, points=points, wait=True)
        logger.info("chunks_stored", extra={"count": len(points)})

    def search(
        self,
        query_embedding: List[float],
        top_k: int,
        doc_name_filter: Optional[str] = None,
    ) -> List[ScoredPoint]:
        """Return nearest document points with payloads, optionally restricted by document name."""
        query_filter = None
        if doc_name_filter:
            query_filter = Filter(
                must=[FieldCondition(key="doc_name", match=MatchValue(value=doc_name_filter))]
            )
        return self._client.query_points(
            collection_name=COLLECTION_HR_POLICIES,
            query=query_embedding,
            limit=top_k,
            with_payload=True,
            query_filter=query_filter,
        ).points

    def retrieve_by_ids(self, ids: List[str]) -> list:
        """Fetch chunk payloads by point ID without vectors; callers must not assume input order."""
        return self._client.retrieve(
            collection_name=COLLECTION_HR_POLICIES,
            ids=ids,
            with_payload=True,
            with_vectors=False,
        )

    def upsert_cache_entry(
        self,
        query_embedding: List[float],
        query_text: str,
        answer: str,
        citations: list,
        model: str,
        verify_verdict: str,
        doc_version_hash: str,
    ) -> str:
        """Store an answer with its corpus version and expiry metadata.

        The caller is responsible for accepting the verification verdict before writing.
        Expiry is stored for filtering; elapsed time alone does not delete stored points.
        """
        now = datetime.now(timezone.utc)
        expiry = now + timedelta(days=CACHE_TTL_DAYS)
        entry_id = str(uuid.uuid4())

        self._client.upsert(
            collection_name=COLLECTION_SEMANTIC_CACHE,
            points=[
                PointStruct(
                    id=entry_id,
                    vector=query_embedding,
                    payload={
                        "query_text": query_text,
                        "answer": answer,
                        "citations": citations,
                        "model": model,
                        "verify_verdict": verify_verdict,
                        "doc_version_hash": doc_version_hash,
                        "expires_at": expiry.isoformat(),
                        "expires_at_ts": expiry.timestamp(),
                    },
                )
            ],
        )
        logger.info("cache_entry_stored", extra={"entry_id": entry_id})
        return entry_id

    def search_cache(
        self,
        query_embedding: List[float],
        current_doc_version_hash: str,
    ) -> Optional[ScoredPoint]:
        """Find a valid answer among the three nearest non-expired cache entries.

        Candidates must meet the similarity threshold and current corpus version.
        Version filtering happens after retrieval, so stale candidates can conceal a valid
        entry outside this limited candidate set. Similarity does not ensure equivalence.
        """
        now_ts = datetime.now(timezone.utc).timestamp()

        results = self._client.query_points(
            collection_name=COLLECTION_SEMANTIC_CACHE,
            query=query_embedding,
            query_filter=Filter(
                must=[FieldCondition(key="expires_at_ts", range=Range(gte=now_ts))]
            ),
            limit=3,
            with_payload=True,
        ).points

        if not results:
            logger.info("cache_miss", extra={"reason": "no_non_expired_entries"})
            return None

        for candidate in results:
            if candidate.score < CACHE_THRESHOLD:
                logger.info(
                    "cache_miss",
                    extra={"reason": "below_threshold", "score": round(candidate.score, 4)},
                )
                return None

            entry_hash = (candidate.payload or {}).get("doc_version_hash", "")
            if entry_hash != current_doc_version_hash:
                logger.info(
                    "cache_miss_candidate",
                    extra={"reason": "doc_version_hash_mismatch", "entry": entry_hash[:8]},
                )
                continue

            logger.info("cache_hit", extra={"score": round(candidate.score, 4)})
            return candidate

        logger.info("cache_miss", extra={"reason": "all_candidates_stale"})
        return None

    def clear_semantic_cache(self) -> None:
        """Delete and recreate the answer-cache collection.

        This is destructive maintenance. Recreate payload indexes separately when needed;
        ordinary corpus changes use version checks rather than this operation.
        """
        self._client.delete_collection(COLLECTION_SEMANTIC_CACHE)
        self._client.create_collection(
            collection_name=COLLECTION_SEMANTIC_CACHE,
            vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
        )
        logger.info("semantic_cache_cleared")
