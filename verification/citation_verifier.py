"""Lightweight citation-presence checks without model inference."""

import re
from typing import List

import pysbd

from observability.structured_logger import get_logger
from verification.schemas import VerificationResult

logger = get_logger(__name__)

_CITATION_RE = re.compile(r'\[(\d+)\]')
# Only the prescribed missing-evidence notice bypasses factual citation checks.
_MISSING_EVIDENCE_RE = re.compile(
    r'^no information was found about [^.]{3,200} in the available excerpts\.$',
    re.IGNORECASE,
)

def _split_sentences(text: str) -> List[str]:
    """Segment English prose while preserving abbreviations, decimals and citations."""
    parts = pysbd.Segmenter(language="en", clean=False).segment(text.strip())
    return [s.strip() for s in parts if s.strip()]


class CitationVerifier:
    """Require an in-range excerpt citation for each factual sentence.

    Citation presence does not establish factual support, numeric correctness,
    or preservation of policy conditions.

    The pipeline separately rejects truncated drafts and out-of-range citation markers.
    Recognised missing-evidence notices are exempt from factual citation checks.
    """

    async def verify(
        self,
        answer_text: str,
        evidence_texts: List[str],
        evidence_chunk_ids: List[str],
        correlation_id: str = "",
        query: str = "",
    ) -> VerificationResult:
        from config.constants import FALLBACK_MESSAGE
        from generation.prompts import REFUSAL_PHRASE

        clean = answer_text.strip()
        if not clean or clean == REFUSAL_PHRASE or clean == FALLBACK_MESSAGE:
            return VerificationResult(
                verdict="neutral",
                passed=True,
                flagged_sentences=[],
            )

        sentences = _split_sentences(clean)
        n_chunks = len(evidence_texts)
        flagged: List[str] = []
        notice_count = 0
        factual_count = 0

        for sentence in sentences:
            if _MISSING_EVIDENCE_RE.match(sentence):
                notice_count += 1
                continue

            factual_count += 1
            cited_indices = [
                int(m) for m in _CITATION_RE.findall(sentence)
                if 1 <= int(m) <= n_chunks
            ]

            if not cited_indices:
                flagged.append(sentence)
                logger.warning(
                    "cv_missing_citation",
                    extra={"correlation_id": correlation_id, "sentence": sentence[:80]},
                )
                continue

        # Notice-only answers are abstentions, not cacheable factual answers.
        if notice_count > 0 and factual_count == 0:
            return VerificationResult(
                verdict="neutral",
                passed=True,
                flagged_sentences=[],
            )

        passed = len(flagged) == 0
        return VerificationResult(
            verdict="pass" if passed else "fail",
            passed=passed,
            flagged_sentences=flagged,
        )
