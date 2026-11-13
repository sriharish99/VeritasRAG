"""Authenticated conversation management and document-scope discovery.

Session IDs group conversations within an authenticated token owner. Each
conversation retains its chosen document scope.
"""
from typing import List

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy.orm import Session

from api.dependencies import get_db
from api.schemas import (
    ConversationCreateRequest,
    ConversationResponse,
    ConversationSummary,
    MessageResponse,
)
from auth.bearer import Principal, require_principal, require_user
from db.models import Conversation as ConversationModel
from db.repository import (
    create_conversation,
    delete_conversation,
    get_conversation,
    get_recent_messages,
)

router = APIRouter(prefix="/conversations")


@router.get("/document-names", response_model=List[str])
def list_document_names(
    db: Session = Depends(get_db),
    _role: str = Depends(require_user),
) -> List[str]:
    """List registered document names for any authenticated caller."""
    from db.document_registry import DocumentRegistry
    return [r.logical_name for r in DocumentRegistry(db).list_all()]


@router.get("", response_model=List[ConversationSummary])
def list_conversations(
    session_id: str = Query(..., description="Filter conversations by session ID"),
    limit: int = Query(20, ge=1, le=100),
    db: Session = Depends(get_db),
    principal: Principal = Depends(require_principal),
) -> List[ConversationSummary]:
    """List the owner’s conversations in this session, newest update first."""
    rows = (
        db.query(ConversationModel)
        .filter(
            ConversationModel.session_id == session_id,
            ConversationModel.owner_token_hash == principal.token_hash,
        )
        .order_by(ConversationModel.updated_at.desc())
        .limit(limit)
        .all()
    )
    return [
        ConversationSummary(
            conversation_id=r.id,
            created_at=r.created_at,
            updated_at=r.updated_at,
            doc_filter=r.doc_filter,
        )
        for r in rows
    ]


@router.post("", response_model=ConversationResponse, status_code=201)
def create(
    body: ConversationCreateRequest,
    db: Session = Depends(get_db),
    principal: Principal = Depends(require_principal),
) -> ConversationResponse:
    """Create a scoped or unrestricted conversation for subsequent query requests."""
    convo = create_conversation(
        db, session_id=body.session_id, doc_filter=body.doc_filter,
        owner_token_hash=principal.token_hash,
    )
    return ConversationResponse(conversation_id=convo.id, created_at=convo.created_at)


@router.get("/{conversation_id}/messages", response_model=List[MessageResponse])
def get_messages(
    conversation_id: str,
    db: Session = Depends(get_db),
    principal: Principal = Depends(require_principal),
) -> List[MessageResponse]:
    """Return up to the latest thousand messages, ordered oldest first."""
    convo = get_conversation(db, conversation_id, owner_token_hash=principal.token_hash)
    if convo is None:
        raise HTTPException(status_code=404, detail=f"Conversation {conversation_id!r} not found.")
    messages = get_recent_messages(db, conversation_id, limit=1000)
    return [
        MessageResponse(
            id=m.id,
            role=m.role,
            content=m.content,
            citations_json=m.citations_json,
            verify_verdict=m.verify_verdict,
            model_used=m.model_used,
            timestamp=m.timestamp,
        )
        for m in messages
    ]


@router.delete("/{conversation_id}")
def delete(
    conversation_id: str,
    db: Session = Depends(get_db),
    principal: Principal = Depends(require_principal),
) -> dict:
    """Delete a conversation and its messages through ORM cascade."""
    deleted = delete_conversation(db, conversation_id, owner_token_hash=principal.token_hash)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Conversation {conversation_id!r} not found.")
    return {"deleted": True}
