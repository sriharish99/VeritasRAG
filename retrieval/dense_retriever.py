"""Local query embedding and document-scoped dense retrieval from the vector store."""
from typing import List, Optional

from config.constants import RETRIEVAL_TOP_K
from ingestion.embedder import embed_text
from ingestion.vector_store import VectorStore
from observability.structured_logger import get_logger
from retrieval.schemas import RetrievedChunk

logger = get_logger(__name__)

def retrieve_dense(
    query: str,
    vector_store: VectorStore,
    top_k: int = RETRIEVAL_TOP_K,
    doc_name_filter: Optional[str] = None,
) -> List[RetrievedChunk]:
    """Embed a non-empty query and return nearest chunks in similarity-score order.

    Apply the optional document-name restriction in the vector search. Read citation
    metadata from point payloads and skip results without source text.
    """
    if not query.strip():
        return []

    query_embedding = embed_text(query)
    results = vector_store.search(
        query_embedding,
        top_k=top_k,
        doc_name_filter=doc_name_filter,
    )

    chunks: List[RetrievedChunk] = []
    for point in results:
        p = point.payload or {}
        if not p.get("text"):
            logger.warning(
                "dense_chunk_missing_text",
                extra={"chunk_id": str(point.id)},
            )
            continue
        chunks.append(
            RetrievedChunk(
                chunk_id=str(point.id),
                doc_id=p.get("doc_id", ""),
                doc_name=p.get("doc_name", ""),
                section=p.get("section", ""),
                page_no=p.get("page_no", 0),
                text=p.get("text", ""),
                contextual_header=p.get("contextual_header", ""),
                source_type=p.get("source_type", "pdf"),
                dense_score=round(float(point.score), 6),
            )
        )

    logger.info(
        "dense_retrieval_complete",
        extra={
            "results": len(chunks),
            "top_score": chunks[0].dense_score if chunks else None,
            "doc_name_filter": doc_name_filter,
        },
    )
    return chunks
