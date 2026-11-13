"""Regenerate a failed draft using the same backend and numbered evidence.

Repair adds failure-specific instructions without retrieval or agent replanning.
Cloud-bound draft text and diagnostics are screened again. Preserve evidence order
and fit the prompt by reducing draft text; unusable repairs produce fallback state.
"""
import asyncio
import time
from typing import Callable, List

import tiktoken

from config.constants import (
    FALLBACK_MESSAGE,
    TOTAL_PROMPT_BUDGET_CLOUD,
    TOTAL_PROMPT_BUDGET_LOCAL,
)
from generation.generator import _extract_citations
from generation.prompts import _SYSTEM_PROMPT, build_evidence_block
from generation.schemas import GenerationResult
from observability.structured_logger import get_logger
from pipeline.state import PipelineState

logger = get_logger(__name__)

_TOKENIZER = tiktoken.get_encoding("cl100k_base")
_PROMPT_OVERHEAD_TOKENS = 100


def _count_tokens(messages: List[dict]) -> int:
    return (
        sum(len(_TOKENIZER.encode(m["content"], disallowed_special=())) for m in messages)
        + _PROMPT_OVERHEAD_TOKENS
    )


def _repair_instruction(gen_result: GenerationResult, flagged_sentences: List[str]) -> str:
    """Choose a repair instruction; flagged sentence text is supplied separately."""
    if gen_result.truncated:
        return (
            "The draft was cut off. Replace it with a shorter complete answer, at most two "
            "sentences per topic, preserving the most important requested details and citations."
        )
    if gen_result.has_invalid_citations:
        n = len(gen_result.evidence_texts)
        return (
            f"Use only excerpt numbers [1] through [{n}]. "
            "Correct invalid citations or remove unsupported claims."
        )
    if not flagged_sentences:
        return "Revise so every claim is supported by a cited excerpt."
    return (
        "Repair the flagged sentences below. Add valid supporting excerpt citations or "
        "remove unsupported claims. Preserve supported content."
    )


def _build_user_content(
    evidence_block: str,
    prompt_query: str,
    prompt_failed_answer: str,
    instruction: str,
    flagged_sentences: List[str],
) -> str:
    flagged_block = "\n".join(f"- {s}" for s in flagged_sentences) if flagged_sentences else "None"
    draft_section = f"Failed draft:\n{prompt_failed_answer}\n\n" if prompt_failed_answer else ""
    return (
        f"Question: {prompt_query}\n\n"
        f"Excerpts:\n{evidence_block}\n\n"
        f"{draft_section}"
        f"Repair instruction:\n{instruction}\n\n"
        f"Flagged sentences, if any:\n{flagged_block}\n\n"
        "Return only the complete replacement answer."
    )


def make_repair_node() -> Callable:
    """Create one targeted regeneration attempt with evidence and input-budget guards.

    Return a GenerationResult for normal verification of the replacement answer.
    Backend failure, empty output, or truncation instead returns explicit fallback state.
    """

    async def repair(state: PipelineState) -> dict:
        start = time.monotonic()
        correlation_id = state.get("correlation_id", "")
        retry_count = state.get("retry_count", 0)
        use_local = state.get("use_local", False)
        query = state.get("query", "")

        gen_result = state.get("generation_result")
        verify_result = state.get("verify_result")
        failed_answer = state.get("answer", "")

        total_budget = TOTAL_PROMPT_BUDGET_LOCAL if use_local else TOTAL_PROMPT_BUDGET_CLOUD

        def _elapsed() -> int:
            return int((time.monotonic() - start) * 1000)

        def _latencies(elapsed_ms: int) -> dict:
            lats = dict(state.get("latency_per_node", {}))

            # Repair contributes to generation totals consumed by metrics.
            lats[f"generation_{retry_count}"] = elapsed_ms
            return lats

        def _hard_fallback(
            elapsed_ms: int, prompt_tokens: int = 0, completion_tokens: int = 0
        ) -> dict:
            return {
                "answer": FALLBACK_MESSAGE,
                "citations": [],
                "total_prompt_tokens": state.get("total_prompt_tokens", 0) + prompt_tokens,
                "total_completion_tokens": state.get("total_completion_tokens", 0) + completion_tokens,
                "fallback": True,
                "latency_per_node": _latencies(elapsed_ms),
            }

        if gen_result is None or not gen_result.evidence_texts:
            logger.warning("repair_no_evidence", extra={"correlation_id": correlation_id})
            return _hard_fallback(_elapsed())

        included_chunk_ids = gen_result.evidence_chunk_ids
        evidence_texts = gen_result.evidence_texts
        chunk_map = {chunk.chunk_id: chunk for chunk in state.get("chunks", [])}
        if (
            len(included_chunk_ids) != len(evidence_texts)
            or any(chunk_id not in chunk_map for chunk_id in included_chunk_ids)
        ):
            logger.warning("repair_evidence_misaligned", extra={"correlation_id": correlation_id})
            return _hard_fallback(_elapsed())

        # Retain the original evidence order so excerpt numbers keep their meaning.
        included_chunks = [chunk_map[chunk_id] for chunk_id in included_chunk_ids]
        flagged = list(verify_result.flagged_sentences) if verify_result else []

        if use_local:
            prompt_query = query
            prompt_failed_answer = failed_answer
        else:
            from ingestion.pii_shield import redact
            prompt_query, _ = redact(
                query,
                correlation_id=correlation_id,
                source="query",
                allowlist=frozenset(),
            )
            prompt_failed_answer, _ = redact(
                failed_answer,
                correlation_id=correlation_id,
                source="answer",
                allowlist=frozenset(),
            )
            flagged = [
                redact(s, correlation_id=correlation_id, source="answer", allowlist=frozenset())[0]
                for s in flagged
            ]

        instruction = _repair_instruction(gen_result, flagged)

        evidence_block, n_evidence_included = build_evidence_block(evidence_texts, use_local=use_local)
        # Preserve the original numbered evidence rather than silently dropping excerpts.
        if n_evidence_included < len(evidence_texts):
            logger.warning(
                "repair_evidence_truncated",
                extra={
                    "correlation_id": correlation_id,
                    "included": n_evidence_included,
                    "total": len(evidence_texts),
                },
            )
            return _hard_fallback(_elapsed())

        user_content = _build_user_content(
            evidence_block, prompt_query, prompt_failed_answer, instruction, flagged
        )
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        if _count_tokens(messages) > total_budget and prompt_failed_answer:
            half_draft = prompt_failed_answer[: len(prompt_failed_answer) // 2]
            messages[1]["content"] = _build_user_content(
                evidence_block, prompt_query, half_draft, instruction, flagged
            )
            if _count_tokens(messages) > total_budget:
                messages[1]["content"] = _build_user_content(
                    evidence_block, prompt_query, "", instruction, flagged
                )

        if _count_tokens(messages) > total_budget:
            logger.warning(
                "repair_budget_exceeded",
                extra={"correlation_id": correlation_id},
            )
            return _hard_fallback(_elapsed())

        try:
            if use_local:
                from generation.clients.ollama_client import OllamaClient
                client = OllamaClient()
            else:
                from generation.clients.groq_client import GroqClient
                client = GroqClient()

            answer, prompt_tokens, completion_tokens, truncated = await asyncio.to_thread(
                lambda: client.complete(messages)
            )
        except Exception as exc:
            logger.warning(
                "repair_generation_failed",
                extra={"correlation_id": correlation_id, "error": str(exc)},
            )
            return _hard_fallback(_elapsed())

        if not answer.strip() or truncated:
            logger.warning(
                "repair_generation_unusable",
                extra={
                    "correlation_id": correlation_id,
                    "empty": not answer.strip(),
                    "truncated": truncated,
                },
            )

            return _hard_fallback(_elapsed(), prompt_tokens, completion_tokens)

        citations, has_invalid = _extract_citations(answer, included_chunks)

        elapsed_ms = _elapsed()

        repair_result = GenerationResult(
            answer=answer,
            citations=citations,
            model_used=client.model_name,
            generation_time_ms=elapsed_ms,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            fallback=False,
            has_invalid_citations=has_invalid,
            truncated=False,
            evidence_chunk_ids=included_chunk_ids,
            evidence_texts=evidence_texts,
        )

        logger.info(
            "repair_complete",
            extra={
                "correlation_id": correlation_id,
                "model": client.model_name,
                "citations": len(citations),
                "has_invalid": has_invalid,
                "elapsed_ms": elapsed_ms,
            },
        )

        return {
            "answer": answer,
            "citations": citations,
            "generation_result": repair_result,
            "total_prompt_tokens": state.get("total_prompt_tokens", 0) + prompt_tokens,
            "total_completion_tokens": state.get("total_completion_tokens", 0) + completion_tokens,
            "latency_per_node": _latencies(elapsed_ms),
        }

    return repair
