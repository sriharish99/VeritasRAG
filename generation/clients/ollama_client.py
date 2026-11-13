"""Local chat completions with explicit input/output context allocation."""

import time
from typing import List, Tuple

import httpx

from config.settings import get_settings
from generation.clients.base_client import BaseLLMClient
from observability.structured_logger import get_logger

logger = get_logger(__name__)

_TEMPERATURE = 0.0
_TIMEOUT = 120.0


# Reserve this output allowance within the configured local context window.
_MAX_TOKENS = 1024


# Coordinate this context window with the local input ceiling and output allowance.
_NUM_CTX = 8192


class OllamaClient(BaseLLMClient):
    """Local completion adapter using the configured service endpoint and model."""

    @property
    def model_name(self) -> str:
        return get_settings().ollama_model

    def complete(self, messages: List[dict]) -> Tuple[str, int, int, bool]:
        """Request a non-streaming local completion and expose backend token usage and stop status."""
        settings = get_settings()
        url = f"{settings.ollama_base_url}/api/chat"
        payload = {
            "model": settings.ollama_model,
            "messages": messages,
            "stream": False,
            "options": {
                "temperature": _TEMPERATURE,
                "num_predict": _MAX_TOKENS,
                "num_ctx": _NUM_CTX,
            },
        }

        start_ms = time.monotonic() * 1000

        response = httpx.post(url, json=payload, timeout=_TIMEOUT)
        response.raise_for_status()

        elapsed_ms = int(time.monotonic() * 1000 - start_ms)
        data = response.json()

        answer = data.get("message", {}).get("content", "")
        prompt_tokens = data.get("prompt_eval_count", 0)
        completion_tokens = data.get("eval_count", 0)
        done_reason = data.get("done_reason", "")
        truncated = done_reason == "length"

        logger.info(
            "ollama_call_complete",
            extra={
                "model": settings.ollama_model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "done_reason": done_reason,
                "truncated": truncated,
                "elapsed_ms": elapsed_ms,
            },
        )
        return answer, prompt_tokens, completion_tokens, truncated
