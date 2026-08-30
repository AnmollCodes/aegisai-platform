"""
AegisAI — Error Model and Typed Exceptions

All API errors follow a single consistent JSON shape:
    {
        "error": {
            "code": "ERROR_CODE",
            "message": "Human-readable description",
            "request_id": "uuid",
            "details": {}          # Optional extra context
        }
    }

Internal stack traces are NEVER returned to API consumers.
They are captured in structured logs with the full request context.

Error codes are defined as string constants so callers can pattern-match
without depending on HTTP status codes alone.
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

try:
    from fastapi import Request
    from fastapi.responses import JSONResponse
except ImportError:  # pragma: no cover
    Request = Any  # type: ignore[assignment,misc]
    JSONResponse = Any  # type: ignore[assignment,misc]

from pydantic import BaseModel

from aegisai.logging import get_logger

logger = get_logger(__name__)


# =============================================================================
# Error response schema
# =============================================================================


class ErrorDetail(BaseModel):
    """The structured error body returned in all non-2xx API responses."""

    code: str
    message: str
    request_id: str = ""
    details: dict[str, Any] = {}


class ErrorResponse(BaseModel):
    """Top-level error response wrapper."""

    error: ErrorDetail


# =============================================================================
# Error codes
# =============================================================================


class ErrorCode:
    """String constants for all error codes.

    Using string constants (not Enum) so they serialize without extra steps
    and can be used as dict keys natively.
    """

    # ─── 4xx ────────────────────────────────────────────────────────────────
    BAD_REQUEST = "BAD_REQUEST"
    VALIDATION_ERROR = "VALIDATION_ERROR"
    UNAUTHORIZED = "UNAUTHORIZED"
    FORBIDDEN = "FORBIDDEN"
    NOT_FOUND = "NOT_FOUND"
    CONFLICT = "CONFLICT"
    RATE_LIMITED = "RATE_LIMITED"
    UNPROCESSABLE = "UNPROCESSABLE_ENTITY"
    PAYLOAD_TOO_LARGE = "PAYLOAD_TOO_LARGE"

    # ─── 5xx ────────────────────────────────────────────────────────────────
    INTERNAL_ERROR = "INTERNAL_SERVER_ERROR"
    SERVICE_UNAVAILABLE = "SERVICE_UNAVAILABLE"
    DEPENDENCY_ERROR = "DEPENDENCY_ERROR"
    DATABASE_ERROR = "DATABASE_ERROR"
    TIMEOUT = "TIMEOUT"

    # ─── Configuration ───────────────────────────────────────────────────────
    CONFIGURATION_ERROR = "CONFIGURATION_ERROR"

    # ─── AI/Model specific ───────────────────────────────────────────────────
    MODEL_ERROR = "MODEL_ERROR"
    CONTEXT_TOO_LONG = "CONTEXT_TOO_LONG"
    GUARDRAIL_VIOLATION = "GUARDRAIL_VIOLATION"
    TOOL_ERROR = "TOOL_ERROR"


# =============================================================================
# Typed exception hierarchy
# =============================================================================


class AegisAIError(Exception):
    """Base exception for all AegisAI application errors.

    All exceptions that should produce a structured API error response
    must inherit from this class.
    """

    code: str = ErrorCode.INTERNAL_ERROR
    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    message: str = "An unexpected error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.message = message or self.__class__.message
        self.details: dict[str, Any] = details or {}
        self.__cause__ = cause
        super().__init__(self.message)

    def to_error_detail(self, request_id: str = "") -> ErrorDetail:
        """Convert this exception to the standard ErrorDetail schema."""
        return ErrorDetail(
            code=self.code,
            message=self.message,
            request_id=request_id,
            details=self.details,
        )


class BadRequestError(AegisAIError):
    """The request was malformed or contained invalid parameters."""

    code = ErrorCode.BAD_REQUEST
    status_code = HTTPStatus.BAD_REQUEST
    message = "Bad request."


class ValidationError(AegisAIError):
    """Request body or parameters failed validation."""

    code = ErrorCode.VALIDATION_ERROR
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    message = "Validation failed."


class UnauthorizedError(AegisAIError):
    """The request lacks valid authentication credentials."""

    code = ErrorCode.UNAUTHORIZED
    status_code = HTTPStatus.UNAUTHORIZED
    message = "Authentication required."


class ForbiddenError(AegisAIError):
    """The authenticated user does not have permission for this action."""

    code = ErrorCode.FORBIDDEN
    status_code = HTTPStatus.FORBIDDEN
    message = "You do not have permission to perform this action."


class NotFoundError(AegisAIError):
    """The requested resource was not found."""

    code = ErrorCode.NOT_FOUND
    status_code = HTTPStatus.NOT_FOUND
    message = "The requested resource was not found."


class ConflictError(AegisAIError):
    """The request conflicts with existing state."""

    code = ErrorCode.CONFLICT
    status_code = HTTPStatus.CONFLICT
    message = "A conflict occurred."


class RateLimitedError(AegisAIError):
    """The client has exceeded the rate limit."""

    code = ErrorCode.RATE_LIMITED
    status_code = HTTPStatus.TOO_MANY_REQUESTS
    message = "Rate limit exceeded. Please try again later."


class PayloadTooLargeError(AegisAIError):
    """The request payload exceeds the configured size limit."""

    code = ErrorCode.PAYLOAD_TOO_LARGE
    status_code = HTTPStatus.REQUEST_ENTITY_TOO_LARGE
    message = "Request payload exceeds size limit."


class ServiceUnavailableError(AegisAIError):
    """A required dependency is unavailable."""

    code = ErrorCode.SERVICE_UNAVAILABLE
    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    message = "Service temporarily unavailable."


class DependencyError(AegisAIError):
    """An external dependency (database, cache, LLM) failed."""

    code = ErrorCode.DEPENDENCY_ERROR
    status_code = HTTPStatus.SERVICE_UNAVAILABLE
    message = "A required dependency is currently unavailable."


class DatabaseError(AegisAIError):
    """A database operation failed."""

    code = ErrorCode.DATABASE_ERROR
    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    message = "A database error occurred."


class ConfigurationError(AegisAIError):
    """Application is misconfigured."""

    code = ErrorCode.CONFIGURATION_ERROR
    status_code = HTTPStatus.INTERNAL_SERVER_ERROR
    message = "Application configuration error."


class ModelError(AegisAIError):
    """An LLM model call failed."""

    code = ErrorCode.MODEL_ERROR
    status_code = HTTPStatus.BAD_GATEWAY
    message = "The AI model request failed."


class GuardrailViolationError(AegisAIError):
    """Content was blocked by a safety guardrail."""

    code = ErrorCode.GUARDRAIL_VIOLATION
    status_code = HTTPStatus.UNPROCESSABLE_ENTITY
    message = "Content was blocked by a safety policy."


# =============================================================================
# FastAPI exception handlers
# =============================================================================


def _get_request_id(request: Request) -> str:
    """Extract the request ID from the request state (set by middleware)."""
    return getattr(request.state, "request_id", "")


async def aegisai_error_handler(request: Request, exc: AegisAIError) -> JSONResponse:
    """Handle AegisAI typed exceptions → structured JSON error response."""
    request_id = _get_request_id(request)

    logger.warning(
        "handled_error",
        error_code=exc.code,
        error_message=exc.message,
        status_code=exc.status_code,
        details=exc.details,
        cause=str(exc.__cause__) if exc.__cause__ else None,
    )

    return JSONResponse(
        status_code=exc.status_code,
        content=ErrorResponse(
            error=exc.to_error_detail(request_id=request_id),
        ).model_dump(),
    )


async def fastapi_validation_error_handler(
    request: Request,
    exc: Exception,
) -> JSONResponse:
    """Handle FastAPI/Pydantic RequestValidationError → structured JSON error."""
    from fastapi.exceptions import RequestValidationError  # local import to avoid cycle

    request_id = _get_request_id(request)

    details: dict[str, Any] = {}
    if isinstance(exc, RequestValidationError):
        details = {"validation_errors": exc.errors()}

    logger.info(
        "validation_error",
        details=details,
    )

    return JSONResponse(
        status_code=HTTPStatus.UNPROCESSABLE_ENTITY,
        content=ErrorResponse(
            error=ErrorDetail(
                code=ErrorCode.VALIDATION_ERROR,
                message="Request validation failed.",
                request_id=request_id,
                details=details,
            ),
        ).model_dump(),
    )


async def unhandled_error_handler(request: Request, exc: Exception) -> JSONResponse:
    """Catch-all handler for unexpected exceptions.

    Logs full details (including traceback) but returns only a generic
    error message to the client — never internal stack traces.
    """
    request_id = _get_request_id(request)

    logger.error(
        "unhandled_error",
        error_type=type(exc).__name__,
        error_message=str(exc),
    )

    return JSONResponse(
        status_code=HTTPStatus.INTERNAL_SERVER_ERROR,
        content=ErrorResponse(
            error=ErrorDetail(
                code=ErrorCode.INTERNAL_ERROR,
                message="An unexpected internal error occurred.",
                request_id=request_id,
            ),
        ).model_dump(),
    )
