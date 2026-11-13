"""Shared state for graph nodes; fields are optional in the TypedDict contract.

build_initial_state supplies request defaults. Nodes return partial updates rather
than replacing the complete state. query becomes the resolved standalone question;
original_query retains the user's wording for persistence and display.
"""
from typing import Any, Dict, List, Optional

from typing_extensions import TypedDict

from generation.schemas import Citation, GenerationResult
from retrieval.schemas import RetrievedChunk, RoutingSignals
from verification.schemas import VerificationResult


class PipelineState(TypedDict, total=False):
    # Request identity: query is updated by rewriting; original_query remains unchanged.
    query: str
    original_query: str
    rewritten_query: str
    correlation_id: str
    session_id: str
    mode: str
    rewrite_backend: str

    # Persisted history is for rewriting; doc_filter constrains all evidence gathering.
    conversation_id: Optional[str]
    conversation_history: List[Dict[str, Any]]
    doc_filter: Optional[str]

    # Retain the standalone query embedding for cache insertion after a passing draft.
    cache_hit: bool
    cached_result: Optional[Any]
    query_embedding: List[float]

    chunks: List[RetrievedChunk]
    retry_count: int

    # Initial retrieval signals guide standard-mode local/cloud selection.
    routing_signals: RoutingSignals
    use_local: bool

    # agent_tool_calls records planning requests; search executions are counted separately.
    agent_active: bool
    agent_tool_calls: int
    agent_search_calls: int
    agent_planning_tokens: int
    agent_latency_ms: int
    agent_stop_reason: str
    agent_tool_calls_log: List[Dict[str, Any]]
    # Clarification can originate from rewriting or agent planning.
    needs_clarification: bool
    clarification_question: str

    generation_result: Optional[GenerationResult]
    answer: str
    citations: List[Citation]
    # Generation usage includes repair; rewrite and planning usage are stored separately.
    total_prompt_tokens: int
    total_completion_tokens: int

    verify_verdict: str
    verify_passed: bool
    verify_result: Optional[VerificationResult]

    final_response: Optional[Dict[str, Any]]
    fallback: bool

    route: str
    # Indexed generation entries include repair; other stages retain their own timings.
    latency_per_node: Dict[str, int]
    rewrite_succeeded: bool
    rewrite_failed: bool
    rewrite_route: str
    rewrite_prompt_tokens: int
    rewrite_completion_tokens: int
