"""Database operations for conversations, credentials, ingestion jobs, and request traces.

Callers supply and close sessions. Write helpers commit their changes; callers must
roll back failed transactions before reusing the session. Read helpers do not commit.
"""
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy.orm import Session

from config.constants import CONVERSATION_HISTORY_WINDOW
from db.models import ApiKey, Conversation, IngestionJob, Message, QueryTrace


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def create_conversation(
    db: Session,
    session_id: str,
    doc_filter: Optional[str] = None,
    owner_token_hash: Optional[str] = None,
) -> Conversation:
    now = _utcnow()
    convo = Conversation(
        id=str(uuid.uuid4()),
        session_id=session_id,
        owner_token_hash=owner_token_hash,
        doc_filter=doc_filter,
        created_at=now,
        updated_at=now,
    )
    db.add(convo)
    db.commit()
    db.refresh(convo)
    return convo


def get_conversation(
    db: Session, conversation_id: str, owner_token_hash: Optional[str] = None,
) -> Optional[Conversation]:
    """Restrict ownership at the API boundary; trusted internal callers may omit it."""
    query = db.query(Conversation).filter(Conversation.id == conversation_id)
    if owner_token_hash is not None:
        query = query.filter(Conversation.owner_token_hash == owner_token_hash)
    return query.first()


def delete_conversation(
    db: Session, conversation_id: str, owner_token_hash: Optional[str] = None,
) -> bool:
    convo = get_conversation(db, conversation_id, owner_token_hash)
    if convo is None:
        return False
    db.delete(convo)
    db.commit()
    return True


def save_conversation_turn(
    db: Session,
    conversation_id: str,
    query: str,
    answer: str,
    citations_json: str,
    verify_verdict: str,
    model_used: Optional[str] = None,
) -> None:
    """Commit a user question and assistant answer together with the conversation update.

    Reject a missing parent before writing. Flush the user message first to assign
    its sequence before the assistant message, without committing a partial turn.
    The caller is responsible for rollback and cleanup if persistence fails.
    """
    convo = get_conversation(db, conversation_id)
    if convo is None:
        raise ValueError(f"Conversation {conversation_id!r} does not exist.")

    now = _utcnow()
    user_msg = Message(
        id=str(uuid.uuid4()),
        conversation_id=conversation_id,
        role="user",
        content=query,
        timestamp=now,
    )
    asst_msg = Message(
        id=str(uuid.uuid4()),
        conversation_id=conversation_id,
        role="assistant",
        content=answer,
        citations_json=citations_json,
        verify_verdict=verify_verdict,
        model_used=model_used,
        timestamp=_utcnow(),
    )
    convo.updated_at = _utcnow()
    db.add(user_msg)
    db.flush()
    db.add(asst_msg)
    db.commit()


def get_recent_messages(
    db: Session,
    conversation_id: str,
    limit: int = CONVERSATION_HISTORY_WINDOW * 2,
) -> List[Message]:
    """Load the newest sequence-ordered messages, then return them oldest first."""
    rows = (
        db.query(Message)
        .filter(Message.conversation_id == conversation_id)
        .order_by(Message.sequence.desc())
        .limit(limit)
        .all()
    )
    return list(reversed(rows))


def create_api_key(db: Session, hashed_token: str, role: str) -> ApiKey:
    key = ApiKey(hashed_token=hashed_token, role=role, created_at=_utcnow())
    db.add(key)
    db.commit()
    db.refresh(key)
    return key


def verify_api_key(db: Session, hashed_token: str) -> Optional[str]:
    """Resolve a stored token hash to its role, or return None when unknown."""
    key = db.query(ApiKey).filter(ApiKey.hashed_token == hashed_token).first()
    return key.role if key else None


def create_ingestion_job(db: Session, job_id: str, doc_name: str) -> IngestionJob:
    job = IngestionJob(
        job_id=job_id,
        doc_name=doc_name,
        status="queued",
        created_at=_utcnow(),
    )
    db.add(job)
    db.commit()
    db.refresh(job)
    return job


def get_ingestion_job(db: Session, job_id: str) -> Optional[IngestionJob]:
    return db.query(IngestionJob).filter(IngestionJob.job_id == job_id).first()


def update_ingestion_job(
    db: Session,
    job_id: str,
    status: str,
    doc_id: Optional[str] = None,
    chunk_count: Optional[int] = None,
    error_message: Optional[str] = None,
) -> Optional[IngestionJob]:
    """Update supplied job fields and record completion time for terminal statuses."""
    job = get_ingestion_job(db, job_id)
    if job is None:
        return None
    job.status = status
    if doc_id is not None:
        job.doc_id = doc_id
    if chunk_count is not None:
        job.chunk_count = chunk_count
    if error_message is not None:
        job.error_message = error_message
    if status in ("complete", "failed"):
        job.completed_at = _utcnow()
    db.commit()
    db.refresh(job)
    return job


def save_query_trace(
    db: Session,
    query: str,
    correlation_id: Optional[str] = None,
    session_id: Optional[str] = None,
    rewritten_query: Optional[str] = None,
    cache_hit: Optional[bool] = None,
    route: Optional[str] = None,
    is_fallback: bool = False,
    model_used: Optional[str] = None,
    verify_verdict: Optional[str] = None,
    retry_count: int = 0,
    agent_active: bool = False,
    agent_planning_tokens: Optional[int] = None,
    agent_ms: Optional[int] = None,
    routing_top1_score: Optional[float] = None,
    routing_gap_score: Optional[float] = None,
    routing_query_len: Optional[int] = None,
    routing_entity_count: Optional[int] = None,
    total_ms: Optional[int] = None,
    rewrite_ms: Optional[int] = None,
    rewrite_route: Optional[str] = None,
    retrieval_ms: Optional[int] = None,
    generation_ms: Optional[int] = None,
    verification_ms: Optional[int] = None,
    citation_count: Optional[int] = None,
    prompt_tokens: Optional[int] = None,
    completion_tokens: Optional[int] = None,
    rewrite_prompt_tokens: Optional[int] = None,
    rewrite_completion_tokens: Optional[int] = None,
    doc_version_hash: Optional[str] = None,
) -> None:
    trace = QueryTrace(
        id=str(uuid.uuid4()),
        correlation_id=correlation_id,
        query=query,
        session_id=session_id,
        rewritten_query=rewritten_query,
        cache_hit=cache_hit,
        route=route,
        is_fallback=is_fallback,
        model_used=model_used,
        verify_verdict=verify_verdict,
        retry_count=retry_count,
        agent_active=agent_active,
        agent_planning_tokens=agent_planning_tokens,
        agent_ms=agent_ms,
        routing_top1_score=routing_top1_score,
        routing_gap_score=routing_gap_score,
        routing_query_len=routing_query_len,
        routing_entity_count=routing_entity_count,
        total_ms=total_ms,
        rewrite_ms=rewrite_ms,
        rewrite_route=rewrite_route,
        retrieval_ms=retrieval_ms,
        generation_ms=generation_ms,
        verification_ms=verification_ms,
        citation_count=citation_count,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        rewrite_prompt_tokens=rewrite_prompt_tokens,
        rewrite_completion_tokens=rewrite_completion_tokens,
        doc_version_hash=doc_version_hash,
        created_at=_utcnow(),
    )
    db.add(trace)
    db.commit()
