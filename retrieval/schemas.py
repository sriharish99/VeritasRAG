"""Evidence and routing contracts shared with generation, orchestration, and diagnostics."""

from typing import List, Optional
from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    """Source evidence with scores populated as it moves through retrieval.

    Payload fields supply citation metadata without reparsing headers. Dense similarity,
    keyword relevance, reciprocal-rank scores, and cross-encoder scores have different
    scales and should not be interpreted as interchangeable probabilities.
    """
    chunk_id: str
    doc_id: str
    doc_name: str
    section: str
    page_no: int
    text: str
    contextual_header: str
    source_type: str = "pdf"

    dense_score: Optional[float] = None
    sparse_score: Optional[float] = None
    rrf_score: Optional[float] = None
    rerank_score: Optional[float] = None


class RetrievalResult(BaseModel):
    """Reranked candidates and elapsed retrieval time, including routing-signal computation.

    Generation may omit candidates to fit its evidence budget.
    """
    query: str
    chunks: List[RetrievedChunk]
    retrieval_time_ms: int


class RoutingSignals(BaseModel):
    """Model-dependent signals consumed by the local/cloud router.

    top1_score is the sigmoid-transformed leading reranker score. score_gap compares
    the first two transformed scores, or is zero when only one result exists.
    Neither value establishes that the retrieved evidence answers the question.

    query_length_tokens uses the routing tokenizer, independently of ingestion token
    counts. entity_count is zero when no entities are found or no extractor is supplied.
    Default zero scores prevent local routing under the current positive thresholds.
    """
    top1_score: float = 0.0
    score_gap: float = 0.0
    query_length_tokens: int = 0
    entity_count: int = 0
