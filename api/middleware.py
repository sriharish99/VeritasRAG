"""Attach request correlation identifiers and record HTTP response timings."""
import time
import uuid

from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import Response

from observability.structured_logger import get_logger

logger = get_logger(__name__)


class CorrelationIdMiddleware(BaseHTTPMiddleware):
    """Use a supplied correlation header or generate a request UUID.

    Store the identifier on request state and echo it on the response. Downstream log
    calls must include it explicitly; this middleware does not inject it into all logs.
    """

    async def dispatch(self, request: Request, call_next) -> Response:
        correlation_id = request.headers.get("X-Correlation-ID", str(uuid.uuid4()))
        request.state.correlation_id = correlation_id
        response = await call_next(request)
        response.headers["X-Correlation-ID"] = correlation_id
        return response


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Record response timings and log failures that escape request handling."""

    async def dispatch(self, request: Request, call_next) -> Response:
        start = time.monotonic()
        correlation_id = getattr(request.state, "correlation_id", "-")

        try:
            response = await call_next(request)
        except Exception:
            logger.exception(
                "http_request_failed",
                extra={
                    "method": request.method,
                    "path": request.url.path,
                    "status_code": 500,
                    "elapsed_ms": int((time.monotonic() - start) * 1000),
                    "correlation_id": correlation_id,
                },
            )
            raise

        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.info(
            "http_request",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "elapsed_ms": elapsed_ms,
                "correlation_id": correlation_id,
            },
        )
        return response
