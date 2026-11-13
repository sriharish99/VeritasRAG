"""Combine dense and keyword candidates, fuse ranks, then rerank for relevance.

Return the selected candidates and local/cloud routing signals. Generation applies
its own evidence budget, so not every returned chunk necessarily reaches the model.
"""
import math
import time
from typing import Optional, Tuple

import tiktoken

from config.constants import RERANK_TOP_N, RETRIEVAL_TOP_K, RRF_K
from ingestion.bm25_index import BM25Index
from ingestion.vector_store import VectorStore
from observability.structured_logger import get_logger
from retrieval.dense_retriever import retrieve_dense
from retrieval.reranker import rerank
from retrieval.rrf_fusion import fuse_rrf
from retrieval.schemas import RetrievalResult, RoutingSignals
from retrieval.sparse_retriever import retrieve_sparse

logger = get_logger(__name__)


def _sigmoid(x: float) -> float:
    """Map a relevance score into (0, 1) with a stable sigmoid; this does not calibrate it."""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    exp_x = math.exp(x)
    return exp_x / (1.0 + exp_x)


# Keep routing thresholds tied to this token counter; embedding counts are separate.
_TOKENIZER = tiktoken.get_encoding("cl100k_base")


def retrieve(
    query: str,
    vector_store: VectorStore,
    bm25_index: BM25Index,
    nlp=None,
    top_k: int = RETRIEVAL_TOP_K,
    top_n: int = RERANK_TOP_N,
    doc_name_filter: Optional[str] = None,
    correlation_id: str = "",
) -> Tuple[RetrievalResult, RoutingSignals]:
    """Run synchronous hybrid retrieval and derive routing signals.

    Dense and keyword searches run sequentially with the same document-name restriction.
    Rerank the entire fused union and retain up to top_n results. Async callers should
    offload this blocking work rather than run it directly on the event loop.

    An optional language model supplies entity counts; omission defaults the count to
    zero. Empty queries or result sets return default routing signals.
    """
    if not query.strip():
        return RetrievalResult(query=query, chunks=[], retrieval_time_ms=0), RoutingSignals()

    start_ms = time.monotonic() * 1000

    dense_chunks = retrieve_dense(
        query, vector_store, top_k=top_k, doc_name_filter=doc_name_filter
    )
    sparse_chunks = retrieve_sparse(
        query, bm25_index, vector_store, top_k=top_k, doc_name_filter=doc_name_filter
    )

    fused_chunks = fuse_rrf(dense_chunks, sparse_chunks, k=RRF_K)

    final_chunks = rerank(query, fused_chunks, top_n=top_n)

    if final_chunks:
        # Reranking populates scores; missing scores indicate a broken stage contract.
        top1_sig = _sigmoid(final_chunks[0].rerank_score)  # type: ignore[arg-type]

        # A single result provides no runner-up comparison, so its gap is zero.
        top2_sig = _sigmoid(final_chunks[1].rerank_score) if len(final_chunks) >= 2 else top1_sig  # type: ignore[arg-type]
        score_gap = round(top1_sig - top2_sig, 4)
        entity_count = len(nlp(query).ents) if nlp is not None else 0
        signals = RoutingSignals(
            top1_score=round(top1_sig, 4),
            score_gap=score_gap,
            query_length_tokens=len(_TOKENIZER.encode(query, disallowed_special=())),
            entity_count=entity_count,
        )
    else:
        signals = RoutingSignals()

    elapsed_ms = int(time.monotonic() * 1000 - start_ms)

    logger.info(
        "retrieval_pipeline_complete",
        extra={
            "correlation_id": correlation_id,
            "dense_candidates": len(dense_chunks),
            "sparse_candidates": len(sparse_chunks),
            "fused_candidates": len(fused_chunks),
            "final_chunks": len(final_chunks),
            "top_rerank_score": final_chunks[0].rerank_score if final_chunks else None,
            "elapsed_ms": elapsed_ms,
            "routing_top1": signals.top1_score,
            "routing_gap": signals.score_gap,
            "routing_query_len": signals.query_length_tokens,
            "routing_entities": signals.entity_count,
        },
    )

    return (
        RetrievalResult(
            query=query,
            chunks=final_chunks,
            retrieval_time_ms=elapsed_ms,
        ),
        signals,
    )
