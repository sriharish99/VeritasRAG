"""Configure optional external graph tracing through environment variables.

The graph framework can emit node spans when tracing is enabled. Provider calls
through the custom generation clients are not automatically instrumented as LLM
spans. Local traces and persisted metrics retain their own usage and timing data.

Inputs and outputs are hidden by default because graph state includes unredacted
questions, history, and evidence. Explicit environment overrides can expose them;
hiding payloads is not a guarantee that all metadata or errors are non-sensitive.
"""
import os

from observability.structured_logger import get_logger

logger = get_logger(__name__)


def setup_langsmith_tracing(settings) -> bool:
    """Enable graph tracing when an API key is configured.

    Configure before graph construction. Missing application credentials explicitly
    disable tracing, including tracing inherited from legacy environment variables.
    Local observability remains independent.
    """
    os.environ["LANGSMITH_TRACING"] = "false"
    os.environ["LANGSMITH_TRACING_V2"] = "false"
    try:
        key = settings.langsmith_api_key
        if not key or key in ("", "your_langsmith_key_here"):
            logger.info("langsmith_tracing_disabled", extra={"reason": "key_not_set"})
            return False

        os.environ["LANGSMITH_API_KEY"] = key
        os.environ["LANGSMITH_PROJECT"] = settings.langsmith_project

        # Configure payload visibility before clients send external traces.
        os.environ.setdefault(
            "LANGSMITH_HIDE_INPUTS", os.environ.get("LANGCHAIN_HIDE_INPUTS", "true")
        )
        os.environ.setdefault(
            "LANGSMITH_HIDE_OUTPUTS", os.environ.get("LANGCHAIN_HIDE_OUTPUTS", "true")
        )

        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_TRACING_V2"] = "true"

        logger.info(
            "langsmith_tracing_enabled",
            extra={"project": settings.langsmith_project},
        )
        return True

    except Exception as exc:
        os.environ["LANGSMITH_TRACING"] = "false"
        os.environ["LANGSMITH_TRACING_V2"] = "false"
        logger.warning("langsmith_tracing_setup_failed", extra={"error": str(exc)})
        return False
