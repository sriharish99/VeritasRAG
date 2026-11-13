"""Cloud chat completions with shared connection handling and usage telemetry."""

import time
from typing import List, Optional, Tuple

from groq import Groq

from config.settings import get_settings
from generation.clients.base_client import BaseLLMClient
from observability.structured_logger import get_logger

logger = get_logger(__name__)

# Output allowance; providers may include reasoning tokens within this limit.
_MAX_TOKENS = 2048
_TEMPERATURE = 0.0

_client: Optional[Groq] = None

def _get_groq() -> Groq:
    """Initialise and reuse one cloud SDK client within this process."""
    global _client
    if _client is None:
        settings = get_settings()
        _client = Groq(api_key=settings.groq_api_key)
    return _client


class GroqClient(BaseLLMClient):
    """Cloud completion adapter with an optional model override.

    The generation model is the default; rewriting can select its own configured model
    while sharing connection handling and the completion-result contract.
    """

    def __init__(self, model: Optional[str] = None) -> None:
        self._model = model or get_settings().groq_generation_model

    @property
    def model_name(self) -> str:
        return self._model

    def complete(self, messages: List[dict]) -> Tuple[str, int, int, bool]:
        """Request a cloud completion and expose provider usage and output-limit status."""
        client = _get_groq()
        start_ms = time.monotonic() * 1000

        response = client.chat.completions.create(
            model=self._model,
            messages=messages,
            max_tokens=_MAX_TOKENS,
            temperature=_TEMPERATURE,
            timeout=30.0,
        )

        elapsed_ms = int(time.monotonic() * 1000 - start_ms)
        choice = response.choices[0] if response.choices else None
        answer = choice.message.content or "" if choice else ""
        finish_reason = choice.finish_reason if choice else None
        truncated = finish_reason == "length"
        usage = response.usage
        prompt_tokens = usage.prompt_tokens if usage else 0
        completion_tokens = usage.completion_tokens if usage else 0

        logger.info(
            "groq_call_complete",
            extra={
                "model": self._model,
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "finish_reason": finish_reason,
                "truncated": truncated,
                "elapsed_ms": elapsed_ms,
            },
        )
        return answer, prompt_tokens, completion_tokens, truncated
