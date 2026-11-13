"""HTTP contracts for document jobs, conversations, health, and operational metrics.

The query endpoint currently shares pipeline request/response models. These models
are independent of ORM records and are assembled explicitly by route handlers.
"""
from typing import Optional

from pydantic import BaseModel


class IngestResponse(BaseModel):
    job_id: str
    doc_name: str
    status: str = "queued"


class JobStatusResponse(BaseModel):
    job_id: str
    doc_name: str
    status: str
    doc_id: Optional[str] = None
    chunk_count: Optional[int] = None
    error_message: Optional[str] = None
    created_at: str
    completed_at: Optional[str] = None


class DocumentListItem(BaseModel):
    doc_id: str
    doc_name: str
    chunk_count: Optional[int] = None
    ingested_at: str
    version: int


class ConversationCreateRequest(BaseModel):
    session_id: str
    doc_filter: Optional[str] = None


class ConversationResponse(BaseModel):
    conversation_id: str
    created_at: str


class ConversationSummary(BaseModel):
    conversation_id: str
    created_at: str
    updated_at: str
    doc_filter: Optional[str] = None


class MessageResponse(BaseModel):
    id: str
    role: str
    content: str
    citations_json: Optional[str] = None
    verify_verdict: Optional[str] = None
    model_used: Optional[str] = None
    timestamp: str


class HealthResponse(BaseModel):
    status: str
    qdrant: bool
    ollama: bool
    bm25_loaded: bool


class AdminStatusResponse(BaseModel):
    qdrant_ok: bool
    ollama_ok: bool
    bm25_loaded: bool
    document_count: int
    cache_entry_count: int


class MetricsResponse(BaseModel):
    total_queries: int
    cache_hit_rate: float
    p50_total_ms: int
    p95_total_ms: int
    p50_noncached_ms: int = 0
    p95_noncached_ms: int = 0
    cloud_pct: float
    local_pct: float
    verification_pass_rate: float
    fallback_rate: float
    # Recorded token usage is an operational total, not a monetary cost estimate.
    groq_estimated_tokens: int
    avg_local_generation_ms: Optional[float] = None
    avg_cloud_generation_ms: Optional[float] = None
    avg_local_generation_n: int = 0
    avg_cloud_generation_n: int = 0
    avg_local_rewrite_ms: Optional[float] = None
    avg_local_rewrite_n: int = 0
    avg_cloud_rewrite_ms: Optional[float] = None
    avg_cloud_rewrite_n: int = 0
