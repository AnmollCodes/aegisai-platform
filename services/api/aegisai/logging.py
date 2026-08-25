"""
AegisAI — Structured Logging

Provides:
- JSON structured logging in production, pretty console in development
- Request ID / Trace ID propagation via contextvars (async-safe)
- Automatic redaction of sensitive fields (API keys, passwords, tokens)
- Per-request context binding

Usage:
    from aegisai.logging import get_logger, request_id_ctx, trace_id_ctx

    logger = get_logger(__name__)
    logger.info("event", user_id=str(user_id), tenant=tenant_slug)

    # Set request context (done in middleware)
    request_id_ctx.set("uuid-here")
"""

from __future__ import annotations

import logging
import sys
from contextvars import ContextVar
from typing import Any, cast

import structlog
from structlog.types import EventDict, WrappedLogger

# ─── Context Variables (async-safe, per-request) ──────────────────────────────
# These are set in middleware and automatically included in all log entries.

request_id_ctx: ContextVar[str] = ContextVar("request_id", default="")
trace_id_ctx: ContextVar[str] = ContextVar("trace_id", default="")

# ─── Sensitive Field Redaction ────────────────────────────────────────────────
_SENSITIVE_FIELD_PATTERNS: frozenset[str] = frozenset(
    {
        "key",
        "password",
        "passwd",
        "secret",
        "token",
        "authorization",
        "auth",
        "credential",
        "private",
        "api_key",
        "apikey",
        "access_token",
        "refresh_token",
        "bearer",
    }
)

_REDACTED = "[REDACTED]"


def _is_sensitive_key(key: str) -> bool:
    """Return True if a log field key looks like it contains sensitive data."""
    lower_key = key.lower()
    return any(pattern in lower_key for pattern in _SENSITIVE_FIELD_PATTERNS)


def _redact_sensitive_fields(
    logger: WrappedLogger,
    method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Structlog processor: redact sensitive fields before logging."""
    for key in list(event_dict.keys()):
        if key != "event" and _is_sensitive_key(key):
            event_dict[key] = _REDACTED
    return event_dict


def _inject_request_context(
    logger: WrappedLogger,
    method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Structlog processor: inject request_id and trace_id from contextvars."""
    request_id = request_id_ctx.get("")
    trace_id = trace_id_ctx.get("")

    if request_id:
        event_dict["request_id"] = request_id
    if trace_id:
        event_dict["trace_id"] = trace_id

    return event_dict


def _add_service_name(
    logger: WrappedLogger,
    method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Structlog processor: add service name to every log entry."""
    event_dict["service"] = "aegisai-api"
    return event_dict


def _add_logger_name(
    logger: WrappedLogger,
    method_name: str,
    event_dict: EventDict,
) -> EventDict:
    """Structlog processor: add logger name if available."""
    if hasattr(logger, "name"):
        event_dict["logger"] = logger.name
    return event_dict


# ─── Logging Setup ────────────────────────────────────────────────────────────


def configure_logging(log_level: str = "INFO", is_production: bool = False) -> None:
    """Configure structlog for the application.

    Call once at application startup, before any log calls.

    Args:
        log_level: One of DEBUG, INFO, WARNING, ERROR, CRITICAL.
        is_production: If True, use JSON renderer. If False, use console renderer.
    """
    log_level_int = getattr(logging, log_level.upper(), logging.INFO)

    # Configure stdlib logging to route through structlog
    logging.basicConfig(
        format="%(message)s",
        stream=sys.stdout,
        level=log_level_int,
    )

    # Silence noisy libraries unless in DEBUG
    if log_level_int > logging.DEBUG:
        logging.getLogger("uvicorn.access").setLevel(logging.WARNING)
        logging.getLogger("sqlalchemy.engine").setLevel(logging.WARNING)
        logging.getLogger("asyncio").setLevel(logging.WARNING)

    shared_processors: list[Any] = [
        structlog.processors.add_log_level,
        _add_logger_name,
        structlog.processors.TimeStamper(fmt="iso"),
        _add_service_name,
        _inject_request_context,
        _redact_sensitive_fields,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]

    if is_production:
        # JSON output — parseable by log aggregators (Datadog, GCP Logging, etc.)
        renderer: Any = structlog.processors.JSONRenderer()
    else:
        # Pretty console output for development
        renderer = structlog.dev.ConsoleRenderer(colors=True)

    structlog.configure(
        processors=shared_processors + [renderer],
        wrapper_class=structlog.make_filtering_bound_logger(log_level_int),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=True,
    )


def get_logger(name: str | None = None) -> structlog.stdlib.BoundLogger:
    """Get a structlog logger bound to the given name.

    Args:
        name: Logger name, typically __name__ of the calling module.

    Returns:
        A bound structlog logger.
    """
    return cast(structlog.stdlib.BoundLogger, structlog.get_logger(name))
