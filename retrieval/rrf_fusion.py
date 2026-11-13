"""Rank-based fusion of dense and keyword candidate lists."""

from collections import defaultdict
from typing import Dict, List

from config.constants import RRF_K
from observability.structured_logger import get_logger
from retrieval.schemas import RetrievedChunk

logger = get_logger(__name__)


def fuse_rrf(
    dense_chunks: List[RetrievedChunk],
    sparse_chunks: List[RetrievedChunk],
    k: int = RRF_K,
) -> List[RetrievedChunk]:
    """Fuse ranked lists by chunk ID using reciprocal rank contributions, 1 / (k + rank).

    Ranks start at one; a chunk present in both lists receives both contributions.
    The smoothing parameter k controls how strongly leading ranks are favoured.
    Retain source scores for diagnostics and return copies without mutating inputs.
    Break equal fusion scores by chunk ID for deterministic ordering.
    """
    if k <= 0:
        raise ValueError("RRF k must be positive.")

    dense_ids = [c.chunk_id for c in dense_chunks]
    if len(dense_ids) != len(set(dense_ids)):
        raise ValueError("dense_chunks contains duplicate chunk IDs.")
    sparse_ids = [c.chunk_id for c in sparse_chunks]
    if len(sparse_ids) != len(set(sparse_ids)):
        raise ValueError("sparse_chunks contains duplicate chunk IDs.")

    chunk_map: Dict[str, RetrievedChunk] = {}
    rrf_scores: Dict[str, float] = defaultdict(float)

# Merge diagnostics without modifying the original dense candidates.
    sparse_score_overlay: Dict[str, float] = {}

    for rank, chunk in enumerate(dense_chunks, start=1):
        rrf_scores[chunk.chunk_id] += 1.0 / (k + rank)
        chunk_map[chunk.chunk_id] = chunk

    for rank, chunk in enumerate(sparse_chunks, start=1):
        rrf_scores[chunk.chunk_id] += 1.0 / (k + rank)
        if chunk.chunk_id not in chunk_map:
            chunk_map[chunk.chunk_id] = chunk
        else:
            sparse_score_overlay[chunk.chunk_id] = chunk.sparse_score

    # Stable tie-breaking keeps results independent of candidate insertion order.
    sorted_ids = sorted(
        rrf_scores,
        key=lambda cid: (-rrf_scores[cid], cid),
    )

    fused: List[RetrievedChunk] = []
    for cid in sorted_ids:
        chunk = chunk_map[cid].model_copy()
        chunk.rrf_score = round(rrf_scores[cid], 6)
        if cid in sparse_score_overlay:
            chunk.sparse_score = sparse_score_overlay[cid]
        fused.append(chunk)

    logger.info(
        "rrf_fusion_complete",
        extra={
            "dense_input": len(dense_chunks),
            "sparse_input": len(sparse_chunks),
            "fused_output": len(fused),
            "top_rrf_score": fused[0].rrf_score if fused else None,
        },
    )
    return fused
