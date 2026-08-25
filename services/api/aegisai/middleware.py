"""
AegisAI — Middleware Stack

Middleware is applied in reverse order (last added = outermost wrapper).
Order of execution for an incoming request:
  1. RequestIDMiddleware  → inject/generate request ID into context
  2. RequestLoggingMiddleware → log request start/end with timing
  3. CORS (FastAPI built-in)

Each middleware is intentionally simple and focused on one concern.
"""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp

from aegisai.logging import get_logger, request_id_ctx, trace_id_ctx

logger = get_logger(__name__)

# HTTP header names
REQUEST_ID_HEADER = "X-Request-ID"
TRACE_ID_HEADER = "X-Trace-ID"


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Inject a correlation/request ID into every request.

    If the client sends X-Request-ID, we use it (allowing end-to-end tracing).
    Otherwise we generate a new UUID4.

    The ID is stored in:
    - request.state.request_id  (accessible in route handlers)
    - request_id_ctx contextvar  (accessible anywhere in the call stack)
    - X-Request-ID response header (for the client to correlate)

    Trace IDs work the same way via X-Trace-ID.
    """

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        # Extract or generate IDs
        request_id = request.headers.get(REQUEST_ID_HEADER) or str(uuid.uuid4())
        trace_id = request.headers.get(TRACE_ID_HEADER) or ""

        # Store in request state (accessible in route handlers via request.state)
        request.state.request_id = request_id
        request.state.trace_id = trace_id

        # Store in contextvars (accessible anywhere without explicit passing)
        request_id_token = request_id_ctx.set(request_id)
        trace_id_token = trace_id_ctx.set(trace_id)

        try:
            response = await call_next(request)
        finally:
            # Always reset context vars — important for worker thread reuse
            request_id_ctx.reset(request_id_token)
            trace_id_ctx.reset(trace_id_token)

        # Echo IDs back in response headers for client-side correlation
        response.headers[REQUEST_ID_HEADER] = request_id
        if trace_id:
            response.headers[TRACE_ID_HEADER] = trace_id

        return response


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """Log structured request/response information for every HTTP request.

    Logs:
    - method, path, status_code, latency_ms on every request
    - Excludes health-check paths from debug noise (configurable)
    - Never logs authorization headers or body content
    """

    # Paths to skip verbose logging for (health checks would spam logs)
    _SKIP_PATHS: frozenset[str] = frozenset({"/health", "/ready"})

    def __init__(self, app: ASGIApp) -> None:
        super().__init__(app)

    async def dispatch(
        self,
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start_ns = time.perf_counter_ns()

        # Only log non-health-check paths at INFO; health checks at DEBUG
        is_health = request.url.path in self._SKIP_PATHS

        if not is_health:
            logger.debug(
                "request_started",
                method=request.method,
                path=request.url.path,
                client_host=request.client.host if request.client else None,
            )

        try:
            response = await call_next(request)
        except Exception as exc:
            elapsed_ms = (time.perf_counter_ns() - start_ns) // 1_000_000
            logger.error(
                "request_failed",
                method=request.method,
                path=request.url.path,
                latency_ms=elapsed_ms,
                error=str(exc),
            )
            raise

        elapsed_ms = (time.perf_counter_ns() - start_ns) // 1_000_000

        log_fn = logger.debug if is_health else logger.info
        log_fn(
            "request_completed",
            method=request.method,
            path=request.url.path,
            status_code=response.status_code,
            latency_ms=elapsed_ms,
        )

        return response
