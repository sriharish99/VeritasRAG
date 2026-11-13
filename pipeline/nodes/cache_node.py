"""Check cached answers for the standalone question without broadening document scope.

Scoped requests and unresolved conversational references bypass reuse. On a miss,
retain the query embedding for later cache insertion. Cache lookup errors become
misses; embedding failures propagate to the caller.
"""
import asyncio
import time
from typing import Callable, List

from ingestion.embedder import embed_text
from observability.structured_logger import get_logger
from pipeline.cache import SemCache
from pipeline.state import PipelineState

logger = get_logger(__name__)


def make_cache_check_node(sem_cache: SemCache) -> Callable:
    """Create the asynchronous cache node, offloading synchronous embedding and storage calls."""

    async def cache_check(state: PipelineState) -> dict:
        start = time.monotonic()
        query = state.get("rewritten_query") or state.get("query", "")
        correlation_id = state.get("correlation_id", "")
        doc_filter = state.get("doc_filter")

        # Cached answers have no document-scope key, so scoped requests bypass reuse.
        if doc_filter:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            latencies = dict(state.get("latency_per_node", {}))
            latencies["cache_check"] = elapsed_ms
            logger.info(
                "cache_bypassed_doc_filter",
                extra={"correlation_id": correlation_id, "doc_filter": doc_filter},
            )
            return {"cache_hit": False, "latency_per_node": latencies}

        if not state.get("rewrite_succeeded", True) and state.get("conversation_history"):
            elapsed_ms = int((time.monotonic() - start) * 1000)
            latencies = dict(state.get("latency_per_node", {}))
            latencies["cache_check"] = elapsed_ms
            logger.info(
                "cache_bypassed_rewrite_failed",
                extra={"correlation_id": correlation_id},
            )
            return {"cache_hit": False, "latency_per_node": latencies}

        embedding: List[float] = await asyncio.to_thread(embed_text, query)

        try:
            cached = await asyncio.to_thread(sem_cache.check, embedding)
        except Exception as exc:
            logger.warning(
                "cache_lookup_failed",
                extra={"correlation_id": correlation_id, "error": str(exc)},
            )
            cached = None

        elapsed_ms = int((time.monotonic() - start) * 1000)
        latencies = dict(state.get("latency_per_node", {}))
        latencies["cache_check"] = elapsed_ms

        if cached is not None:
            logger.info(
                "cache_hit",
                extra={"correlation_id": correlation_id, "elapsed_ms": elapsed_ms},
            )
            return {
                "query_embedding": embedding,
                "cache_hit": True,
                "cached_result": cached,

                "answer": cached.answer,
                "citations": cached.citations,
                "verify_verdict": cached.verify_verdict,
                "route": "cache",
                "latency_per_node": latencies,
            }

        logger.info(
            "cache_miss",
            extra={"correlation_id": correlation_id, "elapsed_ms": elapsed_ms},
        )
        return {
            "query_embedding": embedding,
            "cache_hit": False,
            "latency_per_node": latencies,
        }

    return cache_check
