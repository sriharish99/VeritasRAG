"""Apply the deterministic citation gate to exactly the evidence sent for generation.

Reject truncated drafts and invalid citation indices before sentence checks.
Generation fallbacks skip checks; failed drafts increment the repair counter.
The graph controls repair and response routing from these state updates.
"""
import time
from typing import Callable

from config.constants import FALLBACK_MESSAGE, MAX_RETRY_COUNT
from observability.structured_logger import get_logger
from pipeline.state import PipelineState
from verification.citation_verifier import CitationVerifier

logger = get_logger(__name__)


def make_verification_node(citation_verifier: CitationVerifier) -> Callable:

    async def verification(state: PipelineState) -> dict:
        start = time.monotonic()
        answer = state.get("answer", "")
        correlation_id = state.get("correlation_id", "")
        retry_count = state.get("retry_count", 0)
        gen_result = state.get("generation_result")

        def _elapsed() -> int:
            return int((time.monotonic() - start) * 1000)

        def _latencies(elapsed_ms: int) -> dict:
            lats = dict(state.get("latency_per_node", {}))
            lats[f"verification_{retry_count}"] = elapsed_ms
            return lats

        if gen_result is None:
            elapsed_ms = _elapsed()
            logger.error(
                "cv_missing_gen_result",
                extra={"correlation_id": correlation_id},
            )
            return {
                "answer": FALLBACK_MESSAGE,
                "citations": [],
                "verify_verdict": "fail",
                "verify_passed": False,
                "verify_result": None,
                "fallback": True,
                "latency_per_node": _latencies(elapsed_ms),
            }

        if gen_result.fallback:
            elapsed_ms = _elapsed()
            logger.info(
                "cv_skipped_generation_fallback",
                extra={"correlation_id": correlation_id},
            )
            return {
                "verify_verdict": "neutral",
                "verify_passed": True,
                "verify_result": None,
                "fallback": True,
                "latency_per_node": _latencies(elapsed_ms),
            }

        evidence_texts = gen_result.evidence_texts
        evidence_chunk_ids = gen_result.evidence_chunk_ids
        if len(evidence_texts) != len(evidence_chunk_ids):
            logger.error(
                "cv_evidence_misaligned",
                extra={
                    "correlation_id": correlation_id,
                    "texts_len": len(evidence_texts),
                    "ids_len": len(evidence_chunk_ids),
                },
            )
            evidence_texts = []
            evidence_chunk_ids = []

        if gen_result.truncated or gen_result.has_invalid_citations:
            elapsed_ms = _elapsed()
            logger.warning(
                "cv_downgraded_generation_flags",
                extra={
                    "correlation_id": correlation_id,
                    "truncated": gen_result.truncated,
                    "has_invalid_citations": gen_result.has_invalid_citations,
                },
            )
            new_retry_count = retry_count + 1
            updates = {
                "verify_verdict": "fail",
                "verify_passed": False,
                "verify_result": None,
                "retry_count": new_retry_count,
                "latency_per_node": _latencies(elapsed_ms),
            }
            if new_retry_count > MAX_RETRY_COUNT:
                updates["answer"] = FALLBACK_MESSAGE
                updates["citations"] = []
                updates["fallback"] = True
            return updates

        result = await citation_verifier.verify(
            answer_text=answer,
            evidence_texts=evidence_texts,
            evidence_chunk_ids=evidence_chunk_ids,
            correlation_id=correlation_id,
            query=state.get("query", ""),
        )

        elapsed_ms = _elapsed()
        updates: dict = {
            "verify_verdict": result.verdict,
            "verify_passed": result.passed,
            "verify_result": result,
            "latency_per_node": _latencies(elapsed_ms),
        }

        if not result.passed:
            new_retry_count = retry_count + 1
            updates["retry_count"] = new_retry_count
            logger.warning(
                "cv_verification_failed",
                extra={
                    "correlation_id": correlation_id,
                    "retry_count": new_retry_count,
                    "flagged_sentences": len(result.flagged_sentences),
                },
            )
            if new_retry_count > MAX_RETRY_COUNT:
                updates["answer"] = FALLBACK_MESSAGE
                updates["citations"] = []
                updates["fallback"] = True
                logger.warning(
                    "cv_fallback_triggered",
                    extra={
                        "correlation_id": correlation_id,
                        "retry_count": new_retry_count,
                    },
                )
        else:
            logger.info(
                "cv_verification_passed",
                extra={
                    "correlation_id": correlation_id,
                    "verdict": result.verdict,
                },
            )

        return updates

    return verification
