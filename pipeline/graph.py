"""Build the graph with shared retrieval, cache, verification, and persistence resources.

Rewrite failures and clarification requests skip answer generation. Cache hits skip
retrieval. Draft failures can trigger one same-evidence repair; there is no graph
edge from verification back to retrieval or agent planning.
"""
from langgraph.graph import END, StateGraph

from config.constants import MAX_RETRY_COUNT
from ingestion.bm25_index import BM25Index
from ingestion.vector_store import VectorStore
from observability.structured_logger import get_logger
from pipeline.cache import SemCache
from pipeline.nodes.agent_node import make_agent_node
from pipeline.nodes.cache_node import make_cache_check_node
from pipeline.nodes.calibration_node import make_calibration_node
from pipeline.nodes.generation_node import make_generation_node
from pipeline.nodes.query_rewrite_node import make_query_rewrite_node
from pipeline.nodes.repair_node import make_repair_node
from pipeline.nodes.response_node import make_response_node
from pipeline.nodes.retrieval_node import make_retrieval_node
from pipeline.nodes.router_node import make_routing_decision_node
from pipeline.nodes.verification_node import make_verification_node
from pipeline.router import DeterministicRouter
from pipeline.state import PipelineState
from verification.citation_verifier import CitationVerifier

logger = get_logger(__name__)


def _route_after_rewrite(state: PipelineState) -> str:
    """Send failed rewrites to clarification; otherwise continue to the cache check."""
    return "response" if state.get("rewrite_failed", False) else "cache_check"


def _route_after_cache(state: PipelineState) -> str:
    """Bypass evidence gathering when a cached response is available."""
    return "response" if state.get("cache_hit", False) else "retrieval"


def _route_after_agent(state: PipelineState) -> str:
    """Send clarification requests to response assembly; otherwise select a generation backend."""
    if state.get("needs_clarification", False):
        return "response"
    return "routing_decision"


def _route_after_verification(state: PipelineState) -> str:
    """Continue accepted verdicts to response preparation or route failures to repair.

    The configured retry limit bounds repair. Explicit fallback state skips repair.
    """
    if state.get("verify_passed", False):
        return "pass"
    if state.get("fallback", False):
        return "fallback"
    if state.get("retry_count", 0) <= MAX_RETRY_COUNT:
        return "retry"
    return "fallback"


def _route_after_repair(state: PipelineState) -> str:
    """Send unsuccessful repairs to response; otherwise verify the replacement draft."""
    return "response" if state.get("fallback", False) else "verification"


def build_graph(
    vector_store: VectorStore,
    bm25_index: BM25Index,
    sem_cache: SemCache,
    citation_verifier: CitationVerifier,
    nlp=None,
    conversation_store=None,
):
    """Compile rewrite, cache, retrieval, agent, routing, generation, verification and response nodes.

    The calibration node prepares accepted responses and attempts cache insertion;
    it performs no statistical calibration. Persistence and observability run in the
    response node, including when answering from cache or asking for clarification.
    """
    router = DeterministicRouter()

    query_rewrite = make_query_rewrite_node()
    cache_check = make_cache_check_node(sem_cache)
    retrieval = make_retrieval_node(vector_store, bm25_index, nlp)
    agent = make_agent_node(vector_store, bm25_index, nlp)
    routing_decision = make_routing_decision_node(router)
    generation = make_generation_node()
    verification = make_verification_node(citation_verifier)
    repair = make_repair_node()
    calibration = make_calibration_node(sem_cache)
    response_node = make_response_node(conversation_store=conversation_store)

    g = StateGraph(PipelineState)

    g.add_node("query_rewrite", query_rewrite)
    g.add_node("cache_check", cache_check)
    g.add_node("retrieval", retrieval)
    g.add_node("agent", agent)
    g.add_node("routing_decision", routing_decision)
    g.add_node("generation", generation)
    g.add_node("verification", verification)
    g.add_node("repair", repair)
    g.add_node("calibration", calibration)
    g.add_node("response", response_node)

    g.set_entry_point("query_rewrite")

    g.add_conditional_edges(
        "query_rewrite",
        _route_after_rewrite,
        {"response": "response", "cache_check": "cache_check"},
    )

    g.add_conditional_edges(
        "cache_check",
        _route_after_cache,
        {"response": "response", "retrieval": "retrieval"},
    )

    g.add_edge("retrieval", "agent")

    g.add_conditional_edges(
        "agent",
        _route_after_agent,
        {"response": "response", "routing_decision": "routing_decision"},
    )

    g.add_edge("routing_decision", "generation")
    g.add_edge("generation", "verification")

    g.add_conditional_edges(
        "verification",
        _route_after_verification,
        {
            "pass": "calibration",
            "retry": "repair",
            "fallback": "response",
        },
    )

    g.add_conditional_edges(
        "repair",
        _route_after_repair,
        {"verification": "verification", "response": "response"},
    )

    g.add_edge("calibration", "response")
    g.add_edge("response", END)

    compiled = g.compile()
    logger.info("pipeline_graph_compiled", extra={"nodes": 10})
    return compiled
