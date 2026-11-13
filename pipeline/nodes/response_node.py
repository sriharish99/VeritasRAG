"""Assemble user-facing responses, save exchanges, and record request diagnostics.

Handle normal, cached, clarification and fallback paths. Renumber citations for
display while preserving pre-renumbering answer text in the detailed trace.
Recorded response timing includes persistence but excludes subsequent trace writes.
"""
import asyncio
import time
from typing import Callable

from config.constants import FALLBACK_MESSAGE
from generation.schemas import renumber_citations
from observability.structured_logger import get_logger
from observability.trace_store import QueryTrace, TraceStore
from pipeline.cache import get_doc_version_hash
from pipeline.state import PipelineState

logger = get_logger(__name__)


def _sum_stage_ms(latencies: dict, stage: str) -> int:
    """Sum retry-indexed timings for one stage, including repair under generation."""
    return sum(v for k, v in latencies.items() if k.startswith(f"{stage}_"))


def make_response_node(
    conversation_store=None,
) -> Callable:
    """Create response assembly with optional persistence and best-effort diagnostics."""

    async def response(state: PipelineState) -> dict:
        start = time.monotonic()
        correlation_id = state.get("correlation_id", "")
        cache_hit = state.get("cache_hit", False)
        route = state.get("route", "")
        fallback = state.get("fallback", False)

        final_response = state.get("final_response")
        if final_response is None:
            if state.get("needs_clarification", False):
                clarification_q = state.get("clarification_question") or "Could you clarify your question?"
                final_response = {
                    "answer": clarification_q,
                    "citations": [],
                    "model_used": "",
                    "verify_verdict": "clarification",
                    "cache_hit": False,
                    "conversation_id": state.get("conversation_id"),
                    "correlation_id": correlation_id,
                    "needs_clarification": True,
                    "clarification_question": clarification_q,
                }
            elif cache_hit:
                cached = state.get("cached_result")
                if cached is not None:
                    final_response = {
                        "answer": cached.answer,
                        "citations": cached.citations,
                        "model_used": getattr(cached, "model_used", ""),
                        "verify_verdict": cached.verify_verdict,
                        "cache_hit": True,
                        "conversation_id": state.get("conversation_id"),
                        "correlation_id": correlation_id,
                    }
                else:
                    final_response = _fallback_response(state, correlation_id)
            else:
                final_response = _fallback_response(state, correlation_id)

        # Display numbers may differ from the evidence numbers retained in diagnostics.
        original_answer = final_response.get("answer", "")
        renumbered_answer, renumbered_citations = renumber_citations(
            original_answer,
            final_response.get("citations", []),
        )
        final_response = {
            **final_response,
            "answer": renumbered_answer,
            "citations": renumbered_citations,
        }

        if conversation_store is not None:
            conversation_id = state.get("conversation_id")
            if conversation_id:
                try:
                    await asyncio.to_thread(
                        conversation_store.save_turn,
                        conversation_id,
                        state.get("original_query") or state.get("query", ""),
                        renumbered_answer,
                        renumbered_citations,
                        final_response.get("verify_verdict", ""),
                        final_response.get("model_used", "") or None,
                    )
                except Exception as exc:
                    logger.warning(
                        "conversation_save_failed",
                        extra={"correlation_id": correlation_id, "error": str(exc)},
                    )

        elapsed_ms = int((time.monotonic() - start) * 1000)
        latencies = dict(state.get("latency_per_node", {}))
        latencies["response"] = elapsed_ms
        total_latency_ms = sum(latencies.values())

        signals = state.get("routing_signals")

        try:
            chunks = state.get("chunks", [])
            generation = state.get("generation_result")
            included_ids = set(generation.evidence_chunk_ids) if generation else set()
            chunk_summaries = [
                {
                    "chunk_id": c.chunk_id,
                    "doc_name": c.doc_name,
                    "page_no": c.page_no,
                    "section": c.contextual_header,
                    "rerank_score": round(c.rerank_score or 0.0, 4),
                    "text_preview": c.text[:400],
                    "sent_to_generation": c.chunk_id in included_ids,
                }
                for c in chunks
            ]
            verify_result = state.get("verify_result")
            flagged_sentences = list(verify_result.flagged_sentences) if verify_result else []
            trace = QueryTrace(
                correlation_id=correlation_id,
                query=state.get("original_query") or state.get("query", ""),
                rewritten_query=state.get("rewritten_query", "") or state.get("query", ""),
                answer=original_answer,
                route=route,
                cache_hit=cache_hit,
                verify_verdict=final_response.get("verify_verdict", ""),
                model_used=final_response.get("model_used", ""),
                retry_count=state.get("retry_count", 0),
                total_prompt_tokens=state.get("total_prompt_tokens", 0),
                total_completion_tokens=state.get("total_completion_tokens", 0),
                fallback=state.get("fallback", False),
                doc_version_hash=get_doc_version_hash(),
                latency_per_node=latencies,
                routing_signals=signals.model_dump() if signals else {},
                retrieved_chunks=chunk_summaries,
                flagged_sentences=flagged_sentences,
                agent_planning_calls=state.get("agent_tool_calls", 0),
                agent_search_calls=state.get("agent_search_calls", 0),
                agent_stop_reason=state.get("agent_stop_reason", ""),
                agent_tool_calls_log=state.get("agent_tool_calls_log") or [],
                agent_planning_tokens=state.get("agent_planning_tokens", 0),
                agent_latency_ms=state.get("agent_latency_ms", 0),
            )
            TraceStore.get().add(trace)
        except Exception as exc:
            logger.warning(
                "trace_store_write_failed",
                extra={"correlation_id": correlation_id, "error": str(exc)},
            )

        logger.info(
            "response_complete",
            extra={
                "correlation_id": correlation_id,
                "session_id": state.get("session_id", ""),
                "cache_hit": cache_hit,
                "route": route,
                "fallback": fallback,
                "verify_verdict": final_response.get("verify_verdict", ""),
                "retry_count": state.get("retry_count", 0),
                "agent_active": state.get("agent_active", False),
                "model_used": final_response.get("model_used", ""),
                "routing_top1_score": signals.top1_score if signals else None,
                "routing_gap_score": signals.score_gap if signals else None,
                "routing_query_len": signals.query_length_tokens if signals else None,
                "routing_entity_count": signals.entity_count if signals else None,

                "rewrite_ms": latencies.get("query_rewrite", 0),
                "retrieval_ms": _sum_stage_ms(latencies, "retrieval"),
                "generation_ms": _sum_stage_ms(latencies, "generation"),
                "verification_ms": _sum_stage_ms(latencies, "verification"),
                "total_ms": total_latency_ms,

                "citation_count": len(final_response.get("citations", [])),
                "prompt_tokens": state.get("total_prompt_tokens", 0),
                "completion_tokens": state.get("total_completion_tokens", 0),
                "doc_version_hash": get_doc_version_hash(),
            },
        )

        return {
            "final_response": final_response,
            "latency_per_node": latencies,
        }

    return response


def _fallback_response(state: PipelineState, correlation_id: str) -> dict:
    """Build response metadata from fallback state and the latest generation result."""
    gen_result = state.get("generation_result")
    return {
        "answer": state.get("answer", FALLBACK_MESSAGE),
        "citations": state.get("citations", []),
        "model_used": gen_result.model_used if gen_result else "",
        "verify_verdict": "fail",
        "cache_hit": False,
        "conversation_id": state.get("conversation_id"),
        "correlation_id": correlation_id,
    }
