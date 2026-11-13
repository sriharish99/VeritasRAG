"""Resolve conversational references with the configured local or cloud rewriter.

First turns pass through. Cloud-bound conversation text is screened before sending.
Unusable rewrites set clarification state; the graph then skips retrieval.
The resolved question replaces query for all downstream generation and retrieval.
"""
import asyncio
import time
from typing import Callable

import tiktoken

from config.constants import CONVERSATION_HISTORY_WINDOW
from observability.structured_logger import get_logger
from pipeline.state import PipelineState

logger = get_logger(__name__)

_REWRITE_BUDGET_TOKENS = 2048
_TOKENIZER = tiktoken.get_encoding("cl100k_base")

_SYSTEM_PROMPT = (
    "Rewrite the current follow-up as a standalone question using recent exchanges only "
    "to resolve references.\n\n"
    "Rules:\n"
    "- Preserve every current request, named term, and explicit condition.\n"
    "- Add only the context needed to resolve clear references (pronouns like it, they, "
    "that, the same, those, the policy). Never add topics, comparisons, or requirements, "
    "or narrow a broad request.\n"
    "- Previous assistant answers are conversational context, not verified policy facts.\n"
    "- If the current question identifies its subject and request without needing "
    "conversation context, return it EXACTLY unchanged.\n"
    "- Use history only to resolve missing subjects or references. Never import "
    "eligibility conditions, restrictions, or other details unless the current question "
    "explicitly refers to them.\n"
    "- If a necessary reference is ambiguous, return exactly: CLARIFICATION_REQUIRED\n"
    "- Return only the standalone question or CLARIFICATION_REQUIRED."
)


def make_query_rewrite_node() -> Callable:
    """Create a rewriter that trims oldest history pairs to fit its estimated input budget."""

    async def query_rewrite(state: PipelineState) -> dict:
        start = time.monotonic()
        query = state.get("query", "")
        correlation_id = state.get("correlation_id", "")
        conversation_history = state.get("conversation_history", [])
        rewrite_backend = state.get("rewrite_backend", "cloud")

        if not conversation_history:
            elapsed_ms = int((time.monotonic() - start) * 1000)
            latencies = dict(state.get("latency_per_node", {}))
            latencies["query_rewrite"] = elapsed_ms
            logger.info(
                "query_rewrite_passthrough",
                extra={"correlation_id": correlation_id, "elapsed_ms": elapsed_ms},
            )
            return {
                "original_query": query,
                "rewritten_query": query,
                "rewrite_succeeded": True,
                "rewrite_failed": False,
                "rewrite_route": "passthrough",
                "latency_per_node": latencies,
            }

        raw = conversation_history[-(CONVERSATION_HISTORY_WINDOW * 2):]
        pairs = []
        for i in range(0, len(raw) - 1, 2):
            if raw[i].get("role") == "user" and raw[i + 1].get("role") == "assistant":
                q = raw[i].get("content", "")
                a = raw[i + 1].get("content", "")
                pairs.append((q, a))

        exchanges = "\n\n".join(f"Q: {q}\nA: {a}" for q, a in pairs)
        user_content = f"Recent exchanges:\n\n{exchanges}\n\nFollow-up question: {query}"
        messages = [
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
        ]

        total_tokens = sum(
            len(_TOKENIZER.encode(m["content"], disallowed_special=()))
            for m in messages
        )

        while total_tokens > _REWRITE_BUDGET_TOKENS and len(pairs) > 1:
            pairs = pairs[1:]
            exchanges = "\n\n".join(f"Q: {q}\nA: {a}" for q, a in pairs)
            messages[1]["content"] = f"Recent exchanges:\n\n{exchanges}\n\nFollow-up question: {query}"
            total_tokens = sum(
                len(_TOKENIZER.encode(m["content"], disallowed_special=()))
                for m in messages
            )

        rewritten = query
        rewrite_succeeded = False
        rewrite_failed = False
        actual_route = ""
        rewrite_prompt_tokens = 0
        rewrite_completion_tokens = 0

        if total_tokens > _REWRITE_BUDGET_TOKENS:
            logger.warning(
                "query_rewrite_budget_exceeded",
                extra={
                    "correlation_id": correlation_id,
                    "total_tokens": total_tokens,
                    "budget": _REWRITE_BUDGET_TOKENS,
                    "backend": rewrite_backend,
                },
            )
            rewrite_failed = True
            actual_route = "skipped"
        else:
            # Screen the complete history/question transmission before cloud calls.
            if rewrite_backend == "cloud":
                try:
                    from config.settings import get_settings
                    from ingestion.pii_shield import redact
                    redacted_content, _ = redact(
                        messages[1]["content"],
                        correlation_id=correlation_id,
                        source="query_rewrite",
                        allowlist=frozenset(get_settings().pii_contact_allowlist),
                    )
                    messages[1]["content"] = redacted_content
                except Exception as exc:
                    logger.warning(
                        "query_rewrite_pii_screening_failed",
                        extra={"correlation_id": correlation_id, "error": str(exc)},
                    )
                    rewrite_failed = True

            if not rewrite_failed:
                actual_route = rewrite_backend
                try:
                    if rewrite_backend == "cloud":
                        from config.settings import get_settings
                        from generation.clients.groq_client import GroqClient
                        client = GroqClient(model=get_settings().groq_rewrite_model)
                        answer, rewrite_prompt_tokens, rewrite_completion_tokens, truncated = await asyncio.to_thread(
                            lambda: client.complete(messages)
                        )
                    else:
                        from generation.clients.ollama_client import OllamaClient
                        client = OllamaClient()
                        answer, _, _, truncated = await asyncio.to_thread(
                            lambda: client.complete(messages)
                        )
                    if truncated:
                        logger.warning(
                            "query_rewrite_truncated",
                            extra={"correlation_id": correlation_id, "backend": rewrite_backend},
                        )
                        rewrite_failed = True
                    elif not answer.strip():
                        logger.warning(
                            "query_rewrite_empty",
                            extra={"correlation_id": correlation_id, "backend": rewrite_backend},
                        )
                        rewrite_failed = True
                    elif answer.strip().rstrip(".").strip().upper() == "CLARIFICATION_REQUIRED":
                        logger.info(
                            "query_rewrite_clarification_required",
                            extra={"correlation_id": correlation_id},
                        )
                        rewrite_failed = True
                    else:
                        rewritten = answer.strip()
                        rewrite_succeeded = True
                except Exception as exc:
                    logger.warning(
                        "query_rewrite_failed",
                        extra={"correlation_id": correlation_id, "backend": rewrite_backend, "error": str(exc)},
                    )
                    rewrite_failed = True

        elapsed_ms = int((time.monotonic() - start) * 1000)
        latencies = dict(state.get("latency_per_node", {}))
        latencies["query_rewrite"] = elapsed_ms

        logger.info(
            "query_rewrite_complete",
            extra={
                "correlation_id": correlation_id,
                "backend": rewrite_backend,
                "rewritten": rewritten != query,
                "rewrite_succeeded": rewrite_succeeded,
                "rewrite_failed": rewrite_failed,
                "elapsed_ms": elapsed_ms,
            },
        )

        # Replace the active question while retaining the user's original wording.
        result: dict = {
            "query": rewritten,
            "original_query": query,
            "rewritten_query": rewritten,
            "rewrite_succeeded": rewrite_succeeded,
            "rewrite_failed": rewrite_failed,
            "rewrite_route": actual_route,
            "rewrite_prompt_tokens": rewrite_prompt_tokens,
            "rewrite_completion_tokens": rewrite_completion_tokens,
            "latency_per_node": latencies,
        }
        if rewrite_failed:
            result["needs_clarification"] = True
            result["clarification_question"] = (
                "Could you restate your question with the policy or topic you mean?"
            )
        return result

    return query_rewrite
