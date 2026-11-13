"""Result contract for deterministic citation checks and targeted answer repair."""

from typing import List, Literal

from pydantic import BaseModel


class VerificationResult(BaseModel):
    """Verdict and flagged sentences from the citation gate.

    Passing indicates that the implemented citation checks found no violation;
    it does not establish factual support, numeric correctness or preserved conditions.
    Neutral identifies an abstention or skipped check rather than a factual pass.
    """

    verdict: Literal["pass", "neutral", "fail"]
    passed: bool
    flagged_sentences: List[str]
