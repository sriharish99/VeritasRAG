"""Recent local request diagnostics for the administrator's inspection API."""

import threading
from collections import deque
from datetime import datetime, timezone
from typing import List, Optional

from pydantic import BaseModel, Field


class QueryTrace(BaseModel):
    """Detailed local diagnostics for a completed pipeline request.

    Includes original question/answer text and evidence previews for administrator
    inspection. These records are process-local and may contain unredacted content.
    Persisted dashboard aggregates are written separately through the database layer.
    """
    correlation_id: str
    query: str
    answer: str
    route: str
    cache_hit: bool
    verify_verdict: str = ""
    model_used: str = ""
    # Counts failed verification attempts, not the number of model calls.
    retry_count: int = 0
    # Generation usage includes repair; agent planning is reported separately.
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    fallback: bool = False
    doc_version_hash: str = ""
    rewritten_query: str = ""
    latency_per_node: dict = {}
    routing_signals: dict = {}
    retrieved_chunks: list = []
    flagged_sentences: list = []

    # Agent request counts and usage are separate from answer generation.
    agent_planning_calls: int = 0
    agent_search_calls: int = 0
    agent_stop_reason: str = ""
    agent_tool_calls_log: list = []
    agent_planning_tokens: int = 0
    agent_latency_ms: int = 0
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


class TraceStore:
    """Bounded, process-local window of recent request diagnostics.

    The pipeline writes records and the admin HTTP endpoint exposes them to the UI.
    A deque evicts old records automatically; capacity bounds the number of records,
    not their individual size. The lock protects deque reads and writes.
    """
    _instance: Optional["TraceStore"] = None
    MAX_TRACES: int = 50

    @classmethod
    def get(cls) -> "TraceStore":
        if cls._instance is None:
            cls._instance = TraceStore()
        return cls._instance

    def __init__(self) -> None:
        self._traces: deque = deque(maxlen=self.MAX_TRACES)
        self._lock = threading.Lock()

    def add(self, trace: QueryTrace) -> None:
        with self._lock:
            self._traces.append(trace)

    def get_recent(self, n: int = 50) -> List[QueryTrace]:
        with self._lock:
            traces = list(self._traces)
        return traces[-n:]
