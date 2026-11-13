"""Gather document-scoped hybrid evidence for the resolved question.

The compiled graph invokes retrieval once before optional agent planning.
Retain the configured number of reranked candidates. Later draft repair uses the
same evidence rather than revisiting this node.
"""
import asyncio
import time
from typing import Callable

from config.constants import RERANK_TOP_N, RETRIEVAL_TOP_K
from ingestion.bm25_index import BM25Index
from ingestion.vector_store import VectorStore
from observability.structured_logger import get_logger
from pipeline.state import PipelineState
from retrieval.pipeline import retrieve

logger = get_logger(__name__)


def make_retrieval_node(
    vector_store: VectorStore,
    bm25_index: BM25Index,
    nlp=None,
) -> Callable:
    """Create hybrid retrieval with shared stores and optional entity extraction."""

    async def retrieval(state: PipelineState) -> dict:
        start = time.monotonic()

        query = state.get("rewritten_query") or state.get("query", "")
        correlation_id = state.get("correlation_id", "")
        retry_count = state.get("retry_count", 0)
        doc_filter = state.get("doc_filter")

        rerank_top_n = RERANK_TOP_N

        result, signals = await asyncio.to_thread(
            lambda: retrieve(
                query=query,
                vector_store=vector_store,
                bm25_index=bm25_index,
                nlp=nlp,
                top_k=RETRIEVAL_TOP_K,
                top_n=rerank_top_n,
                doc_name_filter=doc_filter,
                correlation_id=correlation_id,
            )
        )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        latencies = dict(state.get("latency_per_node", {}))

        latencies[f"retrieval_{retry_count}"] = elapsed_ms

        logger.info(
            "retrieval_complete",
            extra={
                "correlation_id": correlation_id,
                "retry_count": retry_count,
                "top_n": rerank_top_n,
                "chunks_returned": len(result.chunks),
                "elapsed_ms": elapsed_ms,
            },
        )

        return {
            "chunks": result.chunks,
            "routing_signals": signals,
            "latency_per_node": latencies,
        }

    return retrieval
