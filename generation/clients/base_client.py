"""Backend-independent interface for synchronous chat completion."""

from abc import ABC, abstractmethod
from typing import List, Tuple


class BaseLLMClient(ABC):
    """Shared synchronous completion contract for local and cloud backends.

    Callers choose a concrete client and handle failures. Async pipeline nodes must
    offload blocking completion calls to avoid occupying the event loop.
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """Model identifier used in responses and telemetry."""
        ...

    @abstractmethod
    def complete(self, messages: List[dict]) -> Tuple[str, int, int, bool]:
        """Complete role/content messages and return text, input tokens, output tokens, and truncation.

        Token usage comes from the backend and may be unavailable. Truncation indicates
        that the provider reported reaching an output limit; it is not a general check
        for incomplete prose. Transport and provider errors propagate to the caller.
        """
        ...
