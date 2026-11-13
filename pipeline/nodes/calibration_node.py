"""Prepare accepted answers and attempt semantic cache insertion.

Despite the node name, no statistical calibration is performed. Only passing answers
with a reusable question embedding are eligible for caching; neutral answers are not.
Cache-write failures must not prevent returning the response.
"""
import asyncio
import time
from typing import Callable

from config.constants import FALLBACK_MESSAGE
from observability.structured_logger import get_logger
from pipeline.cache import CachedResponse, SemCache
from pipeline.state import PipelineState

logger = get_logger(__name__)

def make_calibration_node(sem_cache: SemCache) -> Callable:
    """Create accepted-response preparation and non-blocking cache insertion."""

    async def calibration(state: PipelineState) -> dict:
        start = time.monotonic()
        correlation_id = state.get("correlation_id", "")
        answer = state.get("answer", "")
        citations = state.get("citations", [])
        verify_verdict = state.get("verify_verdict", "fail")
        gen_result = state.get("generation_result")

        model_used = gen_result.model_used if gen_result else ""

        final_response: dict = {
            "answer": answer,
            "citations": citations,
            "model_used": model_used,
            "verify_verdict": verify_verdict,
            "cache_hit": False,
            "conversation_id": state.get("conversation_id"),
            "correlation_id": state.get("correlation_id", ""),
        }

        cached = False
        if verify_verdict == "pass" and answer and answer != FALLBACK_MESSAGE:
            query_embedding = state.get("query_embedding", [])

            query_text = state.get("rewritten_query") or state.get("query", "")
            if query_embedding and query_text:
                try:
                    cached = await asyncio.to_thread(
                        sem_cache.store,
                        query_embedding,
                        query_text,
                        CachedResponse(
                            answer=answer,
                            citations=citations,
                            model_used=model_used,
                            verify_verdict=verify_verdict,
                        ),
                    )
                except Exception as exc:
                    logger.warning(
                        "cache_store_failed",
                        extra={"correlation_id": correlation_id, "error": str(exc)},
                    )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        latencies = dict(state.get("latency_per_node", {}))
        latencies["calibration"] = elapsed_ms

        logger.info(
            "calibration_complete",
            extra={
                "correlation_id": correlation_id,
                "verify_verdict": verify_verdict,
                "cached": cached,
                "elapsed_ms": elapsed_ms,
            },
        )

        return {
            "final_response": final_response,
            "latency_per_node": latencies,
        }

    return calibration
