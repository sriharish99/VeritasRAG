"""Answer, citation, and evidence contracts shared with verification and presentation."""

import re
from typing import List, Tuple

from pydantic import BaseModel, Field

_CITATION_MARKER_RE = re.compile(r'\[(\d+)\]')


def renumber_citations(answer: str, citations: List) -> Tuple[str, List]:
    """Renumber valid citations in order of first appearance, returning copied records.

    Only markers with a matching citation are remapped; unmatched markers are unchanged.
    Unreferenced records are omitted when remapping. Callers must validate citations
    before presentation; this operation does not establish evidence support.
    """
    citation_indices = {c.index for c in citations}
    orig_to_new: dict = {}
    counter = 1
    for m in _CITATION_MARKER_RE.finditer(answer):
        orig = int(m.group(1))
        if orig not in orig_to_new and orig in citation_indices:
            orig_to_new[orig] = counter
            counter += 1
    if not orig_to_new:
        return answer, citations
    new_answer = _CITATION_MARKER_RE.sub(
        lambda m: f"[{orig_to_new.get(int(m.group(1)), int(m.group(1)))}]",
        answer,
    )
    new_citations = sorted(
        (c.model_copy(update={"index": orig_to_new[c.index]}) for c in citations if c.index in orig_to_new),
        key=lambda c: c.index,
    )
    return new_answer, new_citations


class Citation(BaseModel):
    """One source preview keyed by the excerpt number used in an answer."""
    # Excerpt number before presentation renumbering; numbering is one-based.
    index: int
    chunk_id: str
    doc_name: str
    section: str
    page_no: int
    # Display preview from original source text, excluding the contextual header.
    excerpt: str


class GenerationResult(BaseModel):
    """Draft answer, backend usage, and evidence retained for downstream checks."""
    answer: str
    citations: List[Citation]
    model_used: str
    generation_time_ms: int
    prompt_tokens: int
    completion_tokens: int

    # Indicates application fallback rather than a model-generated refusal.
    fallback: bool = False

    has_invalid_citations: bool = False

    # Provider-reported output-limit termination.
    truncated: bool = False

    # Positionally aligned IDs/texts for excerpts actually included in the prompt.
    # Cloud evidence texts are screened copies; verification must use those copies.
    evidence_chunk_ids: List[str] = Field(default_factory=list)
    evidence_texts: List[str] = Field(default_factory=list)
