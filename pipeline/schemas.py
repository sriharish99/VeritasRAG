"""Pipeline request/response contracts and optional conversation persistence."""
import uuid
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field
from typing_extensions import Protocol

from generation.schemas import Citation
from pipeline.state import PipelineState


def _new_correlation_id() -> str:
    """Create a request identifier for correlating logs and traces."""
    return str(uuid.uuid4())


class ConversationStore(Protocol):
    """Persistence interface for loading scoped history and saving completed exchanges."""

    def load_history(
        self, conversation_id: str
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Load role/content history and its optional document-name restriction."""
        ...

    def save_turn(
        self,
        conversation_id: str,
        query: str,
        answer: str,
        citations: List[Any],
        verify_verdict: str,
        model_used: Optional[str] = None,
    ) -> None:
        """Persist one exchange with citation objects, verdict, and model metadata."""
        ...


class QueryRequest(BaseModel):
    """Query contract shared by the API and direct graph callers."""

    query: str
    conversation_id: Optional[str] = None
    session_id: str = ""
    mode: str = "standard"
    rewrite_backend: str = "cloud"
    correlation_id: str = Field(default_factory=_new_correlation_id)


class QueryResponse(BaseModel):
    """User-facing answer or clarification with source citations and request identity."""

    answer: str
    citations: List[Citation]
    model_used: str
    verify_verdict: str
    cache_hit: bool
    conversation_id: Optional[str]
    correlation_id: str
    needs_clarification: bool = False
    clarification_question: Optional[str] = None


def build_initial_state(
    request: QueryRequest,
    conversation_store: Optional[ConversationStore] = None,
) -> PipelineState:
    """Initialise a fresh request and load its persisted conversation scope when available.

    Reject unsupported modes. History-loading errors propagate as RuntimeError rather
    than silently broadening document scope. Without a conversation store, no persisted
    history or document restriction is available.
    """
    if request.mode not in ("standard", "agent"):
        raise NotImplementedError(
            f"mode={request.mode!r} is not yet supported. Use 'standard' or 'agent'."
        )

    history: List[Dict[str, Any]] = []
    doc_filter: Optional[str] = None
    if conversation_store is not None and request.conversation_id:
        # A history-loading failure must not silently remove the document restriction.
        try:
            history, doc_filter = conversation_store.load_history(request.conversation_id)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load conversation {request.conversation_id!r}: {exc}"
            ) from exc

    return PipelineState(
        query=request.query,
        original_query=request.query,
        rewritten_query=request.query,
        correlation_id=request.correlation_id,
        session_id=request.session_id,
        mode=request.mode,
        rewrite_backend=request.rewrite_backend,
        conversation_id=request.conversation_id,
        conversation_history=history,
        doc_filter=doc_filter,
        cache_hit=False,
        cached_result=None,
        query_embedding=[],
        chunks=[],
        retry_count=0,
        routing_signals=None,
        use_local=False,
        agent_active=False,
        agent_tool_calls=0,
        agent_search_calls=0,
        agent_planning_tokens=0,
        agent_latency_ms=0,
        agent_stop_reason="",
        agent_tool_calls_log=[],
        needs_clarification=False,
        clarification_question="",
        generation_result=None,
        answer="",
        citations=[],
        total_prompt_tokens=0,
        total_completion_tokens=0,
        verify_verdict="",
        verify_passed=False,
        verify_result=None,
        final_response=None,
        fallback=False,
        route="",
        latency_per_node={},
        rewrite_route="",
    )
