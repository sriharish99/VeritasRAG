"""Generate the initial answer using the resolved question and selected evidence.

No conversation history is forwarded to generation. Blocking model calls run in a
worker thread; token usage and stage timings are retained for the complete request.
"""
import asyncio
import time
from typing import Callable

from generation.generator import generate
from observability.structured_logger import get_logger
from pipeline.state import PipelineState

logger = get_logger(__name__)


def make_generation_node() -> Callable:
    """Create the initial generation node using the caller-selected backend."""

    async def generation(state: PipelineState) -> dict:
        start = time.monotonic()
        query = state.get("query", "")
        chunks = state.get("chunks", [])
        use_local: bool = state.get("use_local", False)
        correlation_id = state.get("correlation_id", "")
        retry_count = state.get("retry_count", 0)

        gen_result = await asyncio.to_thread(
            lambda: generate(
                query=query,
                chunks=chunks,
                use_local=use_local,
                correlation_id=correlation_id,
            )
        )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        latencies = dict(state.get("latency_per_node", {}))

        latencies[f"generation_{retry_count}"] = elapsed_ms

        logger.info(
            "generation_complete",
            extra={
                "correlation_id": correlation_id,
                "model_used": gen_result.model_used,
                "citations_found": len(gen_result.citations),
                "fallback": gen_result.fallback,
                "elapsed_ms": elapsed_ms,
            },
        )

        total_prompt = state.get("total_prompt_tokens", 0) + gen_result.prompt_tokens
        total_completion = state.get("total_completion_tokens", 0) + gen_result.completion_tokens

        return {
            "answer": gen_result.answer,
            "citations": gen_result.citations,
            "generation_result": gen_result,
            "total_prompt_tokens": total_prompt,
            "total_completion_tokens": total_completion,
            "latency_per_node": latencies,
        }

    return generation
