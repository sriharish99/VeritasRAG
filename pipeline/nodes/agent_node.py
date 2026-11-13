"""Adapt bounded cloud evidence planning to graph state.

Standard requests pass through. Agent retrieval receives the same document scope
as initial retrieval. A non-empty selection replaces evidence; clarification skips
generation. Planner limits and selection policy live in the agent implementation.
"""
import asyncio
import logging
from functools import partial
from typing import Callable, Optional

from agent.bounded_agent import run_bounded_agent
from config.settings import get_settings
from groq import Groq
from ingestion.bm25_index import BM25Index
from ingestion.vector_store import VectorStore
from pipeline.state import PipelineState
from retrieval.pipeline import retrieve

logger = logging.getLogger(__name__)

_groq_client: Optional[Groq] = None


def _get_groq_client() -> Groq:
    """Initialise and reuse the cloud planning client within this process."""
    global _groq_client
    if _groq_client is None:
        settings = get_settings()
        _groq_client = Groq(api_key=settings.groq_api_key, max_retries=0)
    return _groq_client


def make_agent_node(
    vector_store: VectorStore,
    bm25_index: BM25Index,
    nlp=None,
) -> Callable:
    """Create the agent node and its synchronous document-scoped retrieval callback."""

    def _retriever_fn(
        query: str, k: int, doc_filter: Optional[str], *, correlation_id: str
    ):
        result, _ = retrieve(
            query=query,
            vector_store=vector_store,
            bm25_index=bm25_index,
            nlp=nlp,
            top_n=k,
            doc_name_filter=doc_filter,
            correlation_id=correlation_id,
        )
        return result.chunks

    async def agent_node(state: PipelineState) -> dict:
        mode = state.get("mode", "standard")
        cache_hit = state.get("cache_hit", False)

        if mode != "agent" or cache_hit:
            return {}

        query = state.get("rewritten_query") or state.get("query", "")
        initial_chunks = state.get("chunks") or []
        doc_filter = state.get("doc_filter")
        correlation_id = state.get("correlation_id", "")

        try:
            groq_client = _get_groq_client()
        except Exception as exc:
            logger.error("agent_node: could not initialize Groq client: %s", exc)
            return {"agent_active": True, "agent_stop_reason": "error"}

        agent_result = await asyncio.to_thread(
            run_bounded_agent,
            query,
            initial_chunks,
            partial(_retriever_fn, correlation_id=correlation_id),
            groq_client,
            doc_filter=doc_filter,
            correlation_id=correlation_id,
        )

        latencies = dict(state.get("latency_per_node") or {})
        latencies["agent"] = agent_result.agent_latency_ms

        updates: dict = {
            "agent_active": True,
            "agent_tool_calls": agent_result.planning_calls,
            "agent_search_calls": agent_result.search_calls,
            "agent_planning_tokens": agent_result.planning_tokens,
            "agent_latency_ms": agent_result.agent_latency_ms,
            "agent_stop_reason": agent_result.stop_reason,
            "agent_tool_calls_log": agent_result.tool_calls_log,
            "needs_clarification": agent_result.needs_clarification,
            "clarification_question": agent_result.clarification_question,
            "latency_per_node": latencies,
        }

        if agent_result.selected_chunks:
            updates["chunks"] = agent_result.selected_chunks

        return updates

    return agent_node
