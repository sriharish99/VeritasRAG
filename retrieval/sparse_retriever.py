"""Keyword ranking from the local index, hydrated with source payloads from the vector store."""
from typing import List, Optional

from config.constants import RETRIEVAL_TOP_K
from ingestion.bm25_index import BM25Index
from ingestion.vector_store import VectorStore
from observability.structured_logger import get_logger
from retrieval.schemas import RetrievedChunk

logger = get_logger(__name__)


def retrieve_sparse(
    query: str,
    bm25_index: BM25Index,
    vector_store: VectorStore,
    top_k: int = RETRIEVAL_TOP_K,
    doc_name_filter: Optional[str] = None,
) -> List[RetrievedChunk]:
    """Rank by keyword score and restore that order after fetching chunk payloads.

    The keyword index applies the document-name restriction; payloads are checked again
    before returning results. Skip missing points and payloads without source text.
    """
    if not bm25_index.is_ready:
        logger.warning("sparse_retrieval_skipped", extra={"reason": "bm25_index_not_ready"})
        return []

    bm25_hits = bm25_index.search(query, top_k=top_k, doc_name_filter=doc_name_filter)

    if not bm25_hits:
        logger.info(
            "sparse_retrieval_no_hits",
            extra={"query_length": len(query)},
        )
        return []

    hit_ids = [chunk_id for chunk_id, _ in bm25_hits]
    score_map = {chunk_id: score for chunk_id, score in bm25_hits}

    records = vector_store.retrieve_by_ids(hit_ids)

    # Point lookups need not preserve the keyword ranking order.
    record_map = {str(r.id): r for r in records}

    chunks: List[RetrievedChunk] = []
    for chunk_id in hit_ids:
        record = record_map.get(chunk_id)
        if record is None:
            logger.warning("sparse_chunk_not_in_qdrant", extra={"chunk_id": chunk_id})
            continue

        p = record.payload or {}

        if not p.get("text"):
            logger.warning(
                "sparse_chunk_missing_text",
                extra={"chunk_id": chunk_id},
            )
            continue

        if doc_name_filter and (p.get("doc_name") != doc_name_filter):
            continue

        chunks.append(
            RetrievedChunk(
                chunk_id=chunk_id,
                doc_id=p.get("doc_id", ""),
                doc_name=p.get("doc_name", ""),
                section=p.get("section", ""),
                page_no=p.get("page_no", 0),
                text=p.get("text", ""),
                contextual_header=p.get("contextual_header", ""),
                source_type=p.get("source_type", "pdf"),
                sparse_score=round(float(score_map[chunk_id]), 6),
            )
        )

    logger.info(
        "sparse_retrieval_complete",
        extra={
            "results": len(chunks),
            "top_score": chunks[0].sparse_score if chunks else None,
            "doc_name_filter": doc_name_filter,
        },
    )
    return chunks
