"""Persistent application records mapped with SQLAlchemy.

Timestamps are UTC ISO-8601 strings. Conversation messages are removed through ORM
cascade when their parent is deleted. Document text and vectors live outside SQLite;
query traces store operational metadata rather than full generated answers.
"""
from sqlalchemy import Boolean, Column, Float, ForeignKey, Index, Integer, Text
from sqlalchemy.orm import relationship

from db.session import Base


class Conversation(Base):
    __tablename__ = "conversations"

    id = Column(Text, primary_key=True)
    session_id = Column(Text, nullable=False)
    # Trusted offline evaluation may create unowned records; the API cannot access them.
    owner_token_hash = Column(Text, nullable=True, index=True)
    # A conversation's document restriction is loaded with its history.
    doc_filter = Column(Text, nullable=True)
    created_at = Column(Text, nullable=False)
    updated_at = Column(Text, nullable=False)

    messages = relationship(
        "Message", back_populates="conversation", cascade="all, delete-orphan"
    )


class Message(Base):
    __tablename__ = "messages"
    __table_args__ = (
        Index("ix_message_conversation_sequence", "conversation_id", "sequence"),
    )

    # Database order is independent of timestamp resolution; UUIDs remain public IDs.
    sequence = Column(Integer, primary_key=True, autoincrement=True)
    id = Column(Text, nullable=False, unique=True)
    conversation_id = Column(Text, ForeignKey("conversations.id"), nullable=False)
    role = Column(Text, nullable=False)
    content = Column(Text, nullable=False)
    # Assistant citation records are serialised separately from answer text.
    citations_json = Column(Text, nullable=True)
    verify_verdict = Column(Text, nullable=True)
    model_used = Column(Text, nullable=True)
    timestamp = Column(Text, nullable=False)

    conversation = relationship("Conversation", back_populates="messages")


class ApiKey(Base):
    __tablename__ = "api_keys"

    # Persist only the token hash; the raw credential cannot be recovered.
    hashed_token = Column(Text, primary_key=True)
    role = Column(Text, nullable=False)
    created_at = Column(Text, nullable=False)


class DocumentRegistry(Base):
    __tablename__ = "document_registry"

    logical_name = Column(Text, primary_key=True)
    # File-derived UUID; logical names remain the replacement key.
    doc_id = Column(Text, nullable=False)
    version = Column(Integer, default=1)
    chunk_count = Column(Integer, nullable=True)
    ingested_at = Column(Text, nullable=False)
    updated_at = Column(Text, nullable=False)


class IngestionJob(Base):
    __tablename__ = "ingestion_jobs"

    job_id = Column(Text, primary_key=True)
    doc_name = Column(Text, nullable=False)
    status = Column(Text, nullable=False)
    doc_id = Column(Text, nullable=True)
    chunk_count = Column(Integer, nullable=True)
    error_message = Column(Text, nullable=True)
    created_at = Column(Text, nullable=False)
    completed_at = Column(Text, nullable=True)


class QueryTrace(Base):
    __tablename__ = "query_traces"
    __table_args__ = (
        Index("ix_query_trace_created_at", "created_at"),
    )

    id = Column(Text, primary_key=True)
    correlation_id = Column(Text, nullable=True)
    query = Column(Text, nullable=False)
    rewritten_query = Column(Text, nullable=True)
    session_id = Column(Text, nullable=True)
    cache_hit = Column(Boolean, nullable=True)
    route = Column(Text, nullable=True)
    is_fallback = Column(Boolean, default=False)
    model_used = Column(Text, nullable=True)
    verify_verdict = Column(Text, nullable=True)
    retry_count = Column(Integer, default=0)
    agent_active = Column(Boolean, default=False)
    agent_planning_tokens = Column(Integer, nullable=True)
    agent_ms = Column(Integer, nullable=True)
    routing_top1_score = Column(Float, nullable=True)
    routing_gap_score = Column(Float, nullable=True)
    routing_query_len = Column(Integer, nullable=True)
    routing_entity_count = Column(Integer, nullable=True)
    rewrite_ms = Column(Integer, nullable=True)
    rewrite_route = Column(Text, nullable=True)
    retrieval_ms = Column(Integer, nullable=True)
    generation_ms = Column(Integer, nullable=True)
    verification_ms = Column(Integer, nullable=True)
    total_ms = Column(Integer, nullable=True)
    citation_count = Column(Integer, nullable=True)
    # Generation totals include repair; rewrite and planning usage are separate.
    prompt_tokens = Column(Integer, nullable=True)
    completion_tokens = Column(Integer, nullable=True)
    rewrite_prompt_tokens = Column(Integer, nullable=True)
    rewrite_completion_tokens = Column(Integer, nullable=True)
    doc_version_hash = Column(Text, nullable=True)
    created_at = Column(Text, nullable=False)
