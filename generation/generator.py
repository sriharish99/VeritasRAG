"""Generate a draft from a caller-selected backend and map its excerpt citations.

Cloud-bound text is screened before prompt construction; local prompts use original
content. Return the exact included evidence text for downstream verification.
This layer extracts citations but does not establish factual faithfulness.
"""
import re
import time
from typing import FrozenSet, List, Optional, Set, Tuple

import tiktoken

from config.constants import FALLBACK_MESSAGE, MAX_QUERY_TOKENS
from config.settings import get_settings
from generation.clients.base_client import BaseLLMClient
from generation.clients.groq_client import GroqClient
from generation.clients.ollama_client import OllamaClient
from generation.prompts import build_prompt
from generation.schemas import Citation, GenerationResult
from ingestion.pii_shield import redact, screen_transmission
from observability.structured_logger import get_logger
from retrieval.schemas import RetrievedChunk

logger = get_logger(__name__)

_CITATION_RE = re.compile(r"\[(\d+)\]")
_EMPTY_ALLOWLIST: FrozenSet[str] = frozenset()
_TOKENIZER = tiktoken.get_encoding("cl100k_base")


def _extract_citations(
    answer: str, chunks: List[RetrievedChunk]
) -> Tuple[List[Citation], bool]:
    """Map excerpt markers to source metadata and flag out-of-range indices.

    Use only the chunks actually included in the prompt. Citation excerpts are short
    display previews of original source text, not the complete verification evidence.
    """
    all_markers = {int(m) for m in _CITATION_RE.findall(answer)}
    used_indices = sorted(all_markers)
    citations = []
    has_invalid = False
    for idx in used_indices:
        if 1 <= idx <= len(chunks):
            chunk = chunks[idx - 1]

            body_text = (
                chunk.text[len(chunk.contextual_header):].lstrip("\n")
                if chunk.contextual_header and chunk.text.startswith(chunk.contextual_header)
                else chunk.text
            )
            citations.append(
                Citation(
                    index=idx,
                    chunk_id=chunk.chunk_id,
                    doc_name=chunk.doc_name,
                    section=chunk.section,
                    page_no=chunk.page_no,
                    excerpt=body_text[:200],
                )
            )
        else:
            has_invalid = True
    return citations, has_invalid


def generate(
    query: str,
    chunks: List[RetrievedChunk],
    use_local: bool = False,
    correlation_id: str = "",
    allowlist: Optional[Set[str]] = None,
) -> GenerationResult:
    """Build an evidence-bounded prompt, request a draft, and record usage and citations.

    The caller supplies the question, ranked chunks, and local/cloud selection.
    Cloud questions are redacted without exemptions; evidence may retain explicitly
    approved contacts. Originals remain available locally for citation previews.

    Return fallback results for unusable input or empty output. Backend and screening
    exceptions propagate to the pipeline. Truncated drafts are flagged for downstream
    handling rather than accepted here as complete answers.
    """
    start_ms = time.monotonic() * 1000

    if not chunks:
        logger.warning(
            "generation_skipped",
            extra={"reason": "no_chunks", "correlation_id": correlation_id},
        )
        return GenerationResult(
            answer=FALLBACK_MESSAGE,
            citations=[],
            model_used="none",
            generation_time_ms=0,
            prompt_tokens=0,
            completion_tokens=0,
            fallback=True,
        )

    query_tokens = len(_TOKENIZER.encode(query, disallowed_special=()))
    if query_tokens > MAX_QUERY_TOKENS:
        logger.warning(
            "generation_skipped",
            extra={
                "reason": "query_too_long",
                "query_tokens": query_tokens,
                "max_query_tokens": MAX_QUERY_TOKENS,
                "correlation_id": correlation_id,
            },
        )
        return GenerationResult(
            answer=FALLBACK_MESSAGE,
            citations=[],
            model_used="none",
            generation_time_ms=int(time.monotonic() * 1000 - start_ms),
            prompt_tokens=0,
            completion_tokens=0,
            fallback=True,
        )

    client: BaseLLMClient = OllamaClient() if use_local else GroqClient()

    if use_local:
        prompt_query = query
        prompt_chunk_texts = [chunk.text for chunk in chunks]
    else:
        resolved_allowlist: FrozenSet[str] = (
            frozenset(allowlist) if allowlist is not None
            else frozenset(get_settings().pii_contact_allowlist)
        )

        # Contact exemptions apply to policy evidence, not user-supplied text.
        evidence_screening = screen_transmission(
            query="",
            chunks=[chunk.text for chunk in chunks],
            correlation_id=correlation_id,
            allowlist=resolved_allowlist,
        )
        prompt_chunk_texts = evidence_screening.redacted_chunks

        redacted_query, _ = redact(
            query, correlation_id=correlation_id, source="query", allowlist=_EMPTY_ALLOWLIST
        )
        prompt_query = redacted_query

    try:
        messages, n_included = build_prompt(
            query=prompt_query,
            chunk_texts=prompt_chunk_texts,
            use_local=use_local,
        )
    except ValueError as exc:
        logger.warning(
            "generation_skipped",
            extra={
                "reason": "query_exceeds_budget",
                "detail": str(exc),
                "correlation_id": correlation_id,
            },
        )
        return GenerationResult(
            answer=FALLBACK_MESSAGE,
            citations=[],
            model_used="none",
            generation_time_ms=int(time.monotonic() * 1000 - start_ms),
            prompt_tokens=0,
            completion_tokens=0,
            fallback=True,
        )

    if n_included == 0:
        logger.warning(
            "generation_skipped",
            extra={"reason": "empty_evidence_block", "correlation_id": correlation_id},
        )
        return GenerationResult(
            answer=FALLBACK_MESSAGE,
            citations=[],
            model_used=client.model_name,
            generation_time_ms=int(time.monotonic() * 1000 - start_ms),
            prompt_tokens=0,
            completion_tokens=0,
            fallback=True,
        )

    answer, prompt_tokens, completion_tokens, truncated = client.complete(messages)

    if not answer.strip():
        elapsed_ms = int(time.monotonic() * 1000 - start_ms)
        logger.warning(
            "generation_empty_response",
            extra={
                "correlation_id": correlation_id,
                "model": client.model_name,
                "elapsed_ms": elapsed_ms,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
            },
        )
        return GenerationResult(
            answer=FALLBACK_MESSAGE,
            citations=[],
            model_used=client.model_name,
            generation_time_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            fallback=True,
        )

    # Citation numbering and verification must reference the same included prefix.
    included_chunks = chunks[:n_included]
    citations, has_invalid_citations = _extract_citations(answer, included_chunks)
    evidence_chunk_ids = [c.chunk_id for c in included_chunks]
    evidence_texts = list(prompt_chunk_texts[:n_included])

    elapsed_ms = int(time.monotonic() * 1000 - start_ms)

    if has_invalid_citations:
        logger.warning(
            "generation_invalid_citations",
            extra={"correlation_id": correlation_id, "model": client.model_name},
        )
    if truncated:
        logger.warning(
            "generation_truncated",
            extra={"correlation_id": correlation_id, "model": client.model_name},
        )

    logger.info(
        "generation_complete",
        extra={
            "correlation_id": correlation_id,
            "model": client.model_name,
            "use_local": use_local,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "citations_used": len(citations),
            "n_included": n_included,
            "has_invalid_citations": has_invalid_citations,
            "truncated": truncated,
            "elapsed_ms": elapsed_ms,
        },
    )

    return GenerationResult(
        answer=answer,
        citations=citations,
        model_used=client.model_name,
        generation_time_ms=elapsed_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        fallback=False,
        has_invalid_citations=has_invalid_citations,
        truncated=truncated,
        evidence_chunk_ids=evidence_chunk_ids,
        evidence_texts=evidence_texts,
    )
