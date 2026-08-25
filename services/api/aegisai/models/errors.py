"""
AegisAI — Model Gateway Error Hierarchy

Normalizes all provider-specific HTTP errors, timeouts, rate limits,
and malformed responses into typed AegisAI exceptions.
"""

from __future__ import annotations

from typing import Any

from aegisai.errors import AegisAIError, ErrorCode


class ProviderError(AegisAIError):
    """Base exception for all model provider errors."""

    code: str = ErrorCode.MODEL_ERROR
    status_code: int = 502
    retryable: bool = False

    def __init__(
        self,
        message: str = "A model provider error occurred.",
        *,
        provider: str = "unknown",
        model: str = "",
        status_code: int = 502,
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.provider = provider
        self.model = model
        self.retryable = retryable
        extra = details or {}
        extra.update({"provider": provider, "model": model, "retryable": retryable})
        super().__init__(message=message, details=extra, cause=cause)
        self.status_code = status_code


class ProviderAuthError(ProviderError):
    """Authentication or authorization failure with the LLM provider (HTTP 401/403)."""

    code = ErrorCode.UNAUTHORIZED
    status_code = 502  # Downstream client sees 502 Gateway Error if our upstream auth fails
    retryable = False

    def __init__(
        self,
        message: str = "LLM provider authentication failed. Check API key configuration.",
        *,
        provider: str = "openrouter",
        model: str = "",
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message=message,
            provider=provider,
            model=model,
            status_code=502,
            retryable=retryable,
            details=details,
            cause=cause,
        )


class ProviderRateLimitError(ProviderError):
    """Rate limit or quota exceeded with the LLM provider (HTTP 429)."""

    code = ErrorCode.RATE_LIMITED
    status_code = 429
    retryable = True

    def __init__(
        self,
        message: str = "LLM provider rate limit exceeded.",
        *,
        provider: str = "openrouter",
        model: str = "",
        retryable: bool = True,
        retry_after_seconds: float | None = None,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        self.retry_after_seconds = retry_after_seconds
        extra = details or {}
        if retry_after_seconds is not None:
            extra["retry_after_seconds"] = retry_after_seconds
        super().__init__(
            message=message,
            provider=provider,
            model=model,
            status_code=429,
            retryable=retryable,
            details=extra,
            cause=cause,
        )


class ProviderTimeoutError(ProviderError):
    """LLM request timed out."""

    code = ErrorCode.TIMEOUT
    status_code = 504
    retryable = True

    def __init__(
        self,
        message: str = "LLM provider request timed out.",
        *,
        provider: str = "openrouter",
        model: str = "",
        retryable: bool = True,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message=message,
            provider=provider,
            model=model,
            status_code=504,
            retryable=retryable,
            details=details,
            cause=cause,
        )


class ProviderUnavailableError(ProviderError):
    """LLM provider service is unavailable or returned 5xx."""

    code = ErrorCode.SERVICE_UNAVAILABLE
    status_code = 503
    retryable = True

    def __init__(
        self,
        message: str = "LLM provider is currently unavailable.",
        *,
        provider: str = "openrouter",
        model: str = "",
        retryable: bool = True,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message=message,
            provider=provider,
            model=model,
            status_code=503,
            retryable=retryable,
            details=details,
            cause=cause,
        )


class ModelUnavailableError(ProviderError):
    """Requested model is not available or decommissioned."""

    code = ErrorCode.NOT_FOUND
    status_code = 502
    retryable = False

    def __init__(
        self,
        message: str = "The requested LLM model is not available.",
        *,
        provider: str = "openrouter",
        model: str = "",
        retryable: bool = False,
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message=message,
            provider=provider,
            model=model,
            status_code=502,
            retryable=retryable,
            details=details,
            cause=cause,
        )


class MalformedResponseError(ProviderError):
    """Provider returned invalid or unparseable JSON/SSE payload."""

    code = ErrorCode.INTERNAL_ERROR
    status_code = 502
    retryable = True

    def __init__(
        self,
        message: str = "LLM provider returned a malformed response.",
        *,
        provider: str = "openrouter",
        model: str = "",
        details: dict[str, Any] | None = None,
        cause: BaseException | None = None,
    ) -> None:
        super().__init__(
            message=message,
            provider=provider,
            model=model,
            status_code=502,
            retryable=True,
            details=details,
            cause=cause,
        )


class UnsupportedCapabilityError(AegisAIError):
    """The requested feature (e.g. tools, structured output) is not supported by the model."""

    code = ErrorCode.BAD_REQUEST
    status_code = 400

    def __init__(
        self,
        message: str = "Requested capability is not supported by this model.",
        *,
        model: str = "",
        capability: str = "",
        details: dict[str, Any] | None = None,
    ) -> None:
        extra = details or {}
        extra.update({"model": model, "unsupported_capability": capability})
        super().__init__(message=message, details=extra)
