"""Authenticated query execution with server-selected rewrite configuration.

Load conversation context through the pipeline store and persist operational trace
metadata after graph completion. Trace-write failures do not discard the answer.
"""
import asyncio
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from sqlalchemy.orm import Session

from api.dependencies import get_db, get_pipeline_graph
from api.routers.admin_config import get_rewrite_backend
from auth.bearer import Principal, require_principal
from db.repository import get_conversation
from db.conversation_store import ConversationNotFoundError
from observability.structured_logger import get_logger
from pipeline.schemas import QueryRequest, QueryResponse, build_initial_state

router = APIRouter()
logger = get_logger(__name__)

_SUPPORTED_MODES = {"standard", "agent"}


def _sum_stage_ms(latencies: dict, stage: str) -> Optional[int]:
    """Aggregate indexed stage timings; return None when no positive duration is recorded."""
    total = sum(v for k, v in latencies.items() if k.startswith(f"{stage}_"))
    return total if total > 0 else None


@router.post("/query", response_model=QueryResponse)
async def query(
    body: QueryRequest,
    request: Request,
    db: Session = Depends(get_db),
    graph=Depends(get_pipeline_graph),
    principal: Principal = Depends(require_principal),
) -> QueryResponse:
    """Validate the query and invoke the shared graph asynchronously.

    The middleware's correlation ID overrides the body value. Resolve the rewrite
    backend server-side rather than trusting a user-supplied backend selection.
    """
    if not body.query or not body.query.strip():
        raise HTTPException(status_code=422, detail="query must not be empty.")
    if body.mode not in _SUPPORTED_MODES:
        raise HTTPException(
            status_code=422,
            detail=f"mode={body.mode!r} is not supported. Use 'standard' or 'agent'.",
        )
    if not graph:
        raise HTTPException(status_code=503, detail="Pipeline not ready.")

    if body.conversation_id:
        conversation = await asyncio.to_thread(
            get_conversation, db, body.conversation_id, principal.token_hash
        )
        if conversation is None:
            raise HTTPException(status_code=404, detail="Conversation not found.")

    # Administrative configuration, not request fields, selects the rewrite backend.
    correlation_id = getattr(request.state, "correlation_id", None) or body.correlation_id
    request_obj = QueryRequest(
        query=body.query,
        conversation_id=body.conversation_id,
        session_id=body.session_id,
        mode=body.mode,
        rewrite_backend=get_rewrite_backend(),
        correlation_id=correlation_id,
    )

    conversation_store = getattr(request.app.state, "conversation_store", None)

    try:
        # Conversation loading performs blocking database work.
        initial_state = await asyncio.to_thread(
            build_initial_state, request_obj, conversation_store
        )
        final_state = await graph.ainvoke(initial_state)
    except ConversationNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=f"Conversation {body.conversation_id!r} not found.",
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except RuntimeError as exc:
        if isinstance(exc.__cause__, ConversationNotFoundError):
            raise HTTPException(
                status_code=404,
                detail=f"Conversation {body.conversation_id!r} not found.",
            )
        logger.error("query_pipeline_error", extra={"correlation_id": correlation_id, "error": str(exc)})
        raise HTTPException(status_code=500, detail="An internal error occurred.")
    except Exception as exc:
        logger.error("query_pipeline_error", extra={"correlation_id": correlation_id, "error": str(exc)})
        raise HTTPException(status_code=500, detail="An internal error occurred.")

    final_response = final_state.get("final_response") or {}
    response = QueryResponse(
        answer=final_response.get("answer", ""),
        citations=final_response.get("citations", []),
        model_used=final_response.get("model_used", ""),
        verify_verdict=final_response.get("verify_verdict", ""),
        cache_hit=final_response.get("cache_hit", False),
        conversation_id=final_response.get("conversation_id"),
        correlation_id=correlation_id,
        needs_clarification=bool(final_response.get("needs_clarification", False)),
        clarification_question=final_response.get("clarification_question") or None,
    )

    try:
        from db.repository import save_query_trace
        from pipeline.cache import get_doc_version_hash

        latencies: dict = dict(final_state.get("latency_per_node") or {})
        signals = final_state.get("routing_signals")
        cache_hit = bool(final_state.get("cache_hit", False))

        await asyncio.to_thread(
            save_query_trace,
            db,
            final_state.get("original_query") or body.query,
            correlation_id=correlation_id,
            session_id=body.session_id or None,
            rewritten_query=final_state.get("rewritten_query"),
            cache_hit=cache_hit,
            route=final_state.get("route") or None,
            is_fallback=bool(final_state.get("fallback", False)),
            model_used=final_response.get("model_used") or None,
            verify_verdict=final_response.get("verify_verdict") or None,
            retry_count=int(final_state.get("retry_count", 0)),
            agent_active=bool(final_state.get("agent_active", False)),
            agent_planning_tokens=int(final_state.get("agent_planning_tokens", 0)) or None,
            agent_ms=int(final_state.get("agent_latency_ms", 0)) or None,
            routing_top1_score=signals.top1_score if signals else None,
            routing_gap_score=signals.score_gap if signals else None,
            routing_query_len=signals.query_length_tokens if signals else None,
            routing_entity_count=signals.entity_count if signals else None,
            total_ms=sum(latencies.values()) or None,
            rewrite_ms=latencies.get("query_rewrite"),
            rewrite_route=final_state.get("rewrite_route") or None,
            retrieval_ms=_sum_stage_ms(latencies, "retrieval"),
            generation_ms=_sum_stage_ms(latencies, "generation"),
            verification_ms=_sum_stage_ms(latencies, "verification"),
            citation_count=len(final_response.get("citations", [])),
            prompt_tokens=int(final_state.get("total_prompt_tokens", 0)) or None,
            completion_tokens=int(final_state.get("total_completion_tokens", 0)) or None,
            rewrite_prompt_tokens=int(final_state.get("rewrite_prompt_tokens", 0)) or None,
            rewrite_completion_tokens=int(final_state.get("rewrite_completion_tokens", 0)) or None,
            doc_version_hash=get_doc_version_hash() or None,
        )
    except Exception as exc:
        logger.warning("sqlite_trace_write_failed", extra={"correlation_id": correlation_id, "error": str(exc)})

    return response
