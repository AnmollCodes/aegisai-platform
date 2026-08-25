"""
AegisAI — Guardrails Error Taxonomy

Defines the typed exception hierarchy for guardrail policy violations,
infrastructure failures, and configuration errors, integrating with AegisAIError.
"""

from __future__ import annotations

from http import HTTPStatus
from typing import Any

from aegisai.errors import AegisAIError, ErrorCode


class GuardrailError(AegisAIError):
    """Base exception for all guardrail subsystem errors."""

    code: str = ErrorCode.GUARDRAIL_VIOLATION
    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    message: str = "A guardrail error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
        code: str | None = None,
        status_code: int | None = None,
    ) -> None:
        super().__init__(message=message, details=details, cause=cause)
        if code is not None:
            self.code = code
        if status_code is not None:
            self.status_code = status_code

    @property
    def error_code(self) -> str:
        """Alias for self.code for consistent error attribute naming."""
        return self.code


class GuardrailPolicyViolationError(GuardrailError):
    """Raised when a payload or action is blocked by a security policy."""

    code: str = "GUARDRAIL_POLICY_VIOLATION"
    status_code: int = HTTPStatus.BAD_REQUEST
    message: str = "Request violates an active safety policy."

    def __init__(
        self,
        message: str | None = None,
        *,
        reason_code: str = "POLICY_VIOLATION",
        status_code: int = HTTPStatus.BAD_REQUEST,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        merged_details = details or {}
        merged_details["reason_code"] = reason_code
        super().__init__(
            message=message,
            details=merged_details,
            cause=cause,
            code="GUARDRAIL_POLICY_VIOLATION",
            status_code=status_code,
        )
        self.reason_code = reason_code


class GuardrailBlockedError(GuardrailError):
    """Raised when an operation is explicitly blocked by a guardrail policy rule."""

    code: str = "GUARDRAIL_BLOCKED"
    status_code: int = HTTPStatus.BAD_REQUEST
    message: str = "Operation was blocked by guardrail policy."

    def __init__(
        self,
        message: str | None = None,
        *,
        reason_code: str = "ACTION_BLOCKED",
        status_code: int = HTTPStatus.BAD_REQUEST,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        merged_details = details or {}
        merged_details["reason_code"] = reason_code
        super().__init__(
            message=message,
            details=merged_details,
            cause=cause,
            code="GUARDRAIL_BLOCKED",
            status_code=status_code,
        )
        self.reason_code = reason_code


class GuardrailInfrastructureError(GuardrailError):
    """Raised when the guardrail engine encounters an internal failure."""

    code: str = "GUARDRAIL_INTERNAL_ERROR"
    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    message: str = "Guardrail infrastructure encountered an internal error."

    def __init__(
        self,
        message: str | None = None,
        *,
        status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message=message,
            details=details,
            cause=cause,
            code="GUARDRAIL_INTERNAL_ERROR",
            status_code=status_code,
        )


class GuardrailConfigurationError(GuardrailError):
    """Raised when guardrail configuration or registry state is invalid."""

    code: str = "GUARDRAIL_CONFIGURATION_ERROR"
    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    message: str = "Guardrail configuration is invalid."

    def __init__(
        self,
        message: str | None = None,
        *,
        status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message=message,
            details=details,
            cause=cause,
            code="GUARDRAIL_CONFIGURATION_ERROR",
            status_code=status_code,
        )


class GuardrailPolicyLoadError(GuardrailError):
    """Raised when a policy YAML document cannot be loaded, parsed, or verified."""

    code: str = "GUARDRAIL_POLICY_LOAD_ERROR"
    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    message: str = "Failed to load or verify guardrail policy document."

    def __init__(
        self,
        message: str | None = None,
        *,
        status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message=message,
            details=details,
            cause=cause,
            code="GUARDRAIL_POLICY_LOAD_ERROR",
            status_code=status_code,
        )


class GuardrailTransformationError(GuardrailError):
    """Raised when a sanitization or transformation step fails to execute."""

    code: str = "GUARDRAIL_TRANSFORMATION_ERROR"
    status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR
    message: str = "Failed to apply guardrail transformation."

    def __init__(
        self,
        message: str | None = None,
        *,
        status_code: int = HTTPStatus.INTERNAL_SERVER_ERROR,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message=message,
            details=details,
            cause=cause,
            code="GUARDRAIL_TRANSFORMATION_ERROR",
            status_code=status_code,
        )
