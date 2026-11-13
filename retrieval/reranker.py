"""Local cross-encoder relevance scoring over fused retrieval candidates."""

from typing import List

from config.constants import RERANK_TOP_N
from observability.structured_logger import get_logger
from retrieval.schemas import RetrievedChunk

logger = get_logger(__name__)


# Reuse one local model; importing this module does not load its weights.
_model = None
_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def _get_model():
    """Lazily load and reuse the local cross-encoder within this process."""
    global _model
    if _model is None:
        from sentence_transformers import CrossEncoder
        logger.info("reranker_loading", extra={"model": _MODEL_NAME})
        _model = CrossEncoder(_MODEL_NAME)
        logger.info("reranker_loaded", extra={"model": _MODEL_NAME})
    return _model


def warmup() -> None:
    """Load the local reranker before serving requests to avoid first-use loading latency."""
    _get_model()


def rerank(
    query: str,
    chunks: List[RetrievedChunk],
    top_n: int = RERANK_TOP_N,
) -> List[RetrievedChunk]:
    """Score query/passage pairs jointly and return the highest-scoring candidates.

    Remove the contextual header from passages before scoring; preserve source metadata
    and earlier retrieval scores on copied chunks. Scores determine relevance ordering,
    not factual support or answer completeness. The model's token limit can truncate
    long pairs, and all supplied candidates incur inference work.
    """
    if top_n <= 0:
        raise ValueError("top_n must be a positive integer.")
    if not query.strip() or not chunks:
        return []

    model = _get_model()

    def _body(chunk: RetrievedChunk) -> str:
        if chunk.contextual_header and chunk.text.startswith(chunk.contextual_header):
            return chunk.text[len(chunk.contextual_header):].lstrip("\n")
        return chunk.text

    # Score passage bodies while retaining contextual metadata for citations.
    pairs = [(query, _body(chunk)) for chunk in chunks]
    scores = model.predict(pairs)

    reranked_chunks = []
    for chunk, score in zip(chunks, scores):
        reranked_chunk = chunk.model_copy()
        reranked_chunk.rerank_score = round(float(score), 6)
        reranked_chunks.append(reranked_chunk)

    reranked = sorted(reranked_chunks, key=lambda c: c.rerank_score, reverse=True)
    logger.info(
        "reranking_complete",
        extra={
            "input_chunks": len(chunks),
            "top_n": top_n,
            "top_score": reranked[0].rerank_score if reranked else None,

            "rerank_score_spread": (
                round(reranked[0].rerank_score - reranked[min(top_n - 1, len(reranked) - 1)].rerank_score, 4)
                if len(reranked) >= 2 else 0.0
            ),
        },
    )
    return reranked[:top_n]
