"""Persist exchanges and load history through the pipeline's conversation-store interface.

Open and close a session per call so the shared store instance holds no mutable
session state. Blocking calls can be offloaded to worker threads by the caller.
"""
import json
from typing import Any, Dict, List, Optional, Tuple

import db.repository as repo
from config.constants import CONVERSATION_HISTORY_WINDOW
from db.session import SessionLocal
from observability.structured_logger import get_logger

logger = get_logger(__name__)


class ConversationNotFoundError(RuntimeError):
    """The requested conversation is absent; its history and document scope cannot be loaded."""


class SQLiteConversationStore:
    """SQLite implementation of the pipeline conversation persistence interface."""

    def load_history(
        self, conversation_id: str
    ) -> Tuple[List[Dict[str, Any]], Optional[str]]:
        """Load recent messages in insertion order together with the stored document scope.

        Raise ConversationNotFoundError rather than treating an unknown conversation as
        an unrestricted new chat. The configured history window counts complete pairs.
        """
        db = SessionLocal()
        try:
            convo = repo.get_conversation(db, conversation_id)
            if convo is None:
                raise ConversationNotFoundError(conversation_id)
            messages = repo.get_recent_messages(
                db, conversation_id, limit=CONVERSATION_HISTORY_WINDOW * 2
            )
            history = [{"role": m.role, "content": m.content} for m in messages]
            return history, convo.doc_filter
        finally:
            db.close()

    def save_turn(
        self,
        conversation_id: str,
        query: str,
        answer: str,
        citations: List[Any],
        verify_verdict: str,
        model_used: Optional[str] = None,
    ) -> None:
        """Serialise citations and commit a complete user/assistant exchange.

        Roll back on persistence failure and propagate the exception; the pipeline decides
        whether the failed save should prevent returning the generated response.
        """
        citations_json = json.dumps(
            [c.model_dump() if hasattr(c, "model_dump") else c for c in citations]
        )
        db = SessionLocal()
        try:
            repo.save_conversation_turn(
                db,
                conversation_id=conversation_id,
                query=query,
                answer=answer,
                citations_json=citations_json,
                verify_verdict=verify_verdict,
                model_used=model_used,
            )
            logger.info(
                "conversation_turn_saved",
                extra={"conversation_id": conversation_id, "verify_verdict": verify_verdict},
            )
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()
