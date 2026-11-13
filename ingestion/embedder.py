"""Generate local-service embeddings for ingestion and retrieval.

Batches preserve input order and process one text at a time. Query and document
embeddings use the same local service and must match the vector-store dimension.
"""
import time
from typing import List

import httpx

from config.settings import get_settings
from observability.structured_logger import get_logger

logger = get_logger(__name__)


# Includes the initial request; backoff occurs only when another attempt remains.
_MAX_RETRIES = 3


_RETRY_BACKOFF = [1.0, 2.0, 4.0]


def embed_text(text: str) -> List[float]:
    """Embed one text through the local service.

    Retry connection failures, timeouts, and server errors. Client errors and malformed
    responses fail immediately. The returned vector must match the expected dimension.
    """
    settings = get_settings()
    url = f"{settings.ollama_base_url}/api/embeddings"
    payload = {"model": "nomic-embed-text", "prompt": text}

    last_error: Exception = RuntimeError("No attempts made.")

    for attempt, backoff in enumerate(_RETRY_BACKOFF[:_MAX_RETRIES], start=1):
        try:
            response = httpx.post(url, json=payload, timeout=30.0)
            response.raise_for_status()
            embedding: List[float] = response.json()["embedding"]
            if len(embedding) != 768:
                raise ValueError(f"Expected 768-dim, got {len(embedding)}-dim.")
            logger.debug("embedding_generated", extra={"attempt": attempt})
            return embedding

        except (httpx.TimeoutException, httpx.ConnectError) as exc:
            last_error = exc
            logger.warning("embedding_retry", extra={"attempt": attempt, "error": str(exc)})
            if attempt < _MAX_RETRIES:
                time.sleep(backoff)

        except httpx.HTTPStatusError as exc:
            if exc.response.status_code >= 500:
                last_error = exc
                logger.warning("embedding_retry", extra={"attempt": attempt, "error": f"HTTP {exc.response.status_code}"})
                if attempt < _MAX_RETRIES:
                    time.sleep(backoff)
            else:
                raise RuntimeError(f"Embedding failed (HTTP {exc.response.status_code})") from exc

        except (KeyError, ValueError) as exc:
            raise RuntimeError(f"Embedding malformed response: {exc}") from exc

    raise RuntimeError(
        f"Ollama embedding failed after {_MAX_RETRIES} attempts. Last: {last_error}"
    ) from last_error


def embed_batch(texts: List[str]) -> List[List[float]]:
    """Embed texts sequentially in input order to limit concurrent inference pressure.

    A failed request stops the batch and propagates its exception.
    """
    return [embed_text(text) for text in texts]
