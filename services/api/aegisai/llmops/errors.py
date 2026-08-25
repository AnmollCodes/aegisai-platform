"""
AegisAI — LLMOps Exception Hierarchy

Defines error types for the LLMOps telemetry and observability layer.
Observability errors are structured to enable non-blocking fail-open handling.
"""

from __future__ import annotations


class LLMOpsError(Exception):
    """Base exception for all LLMOps subsystem errors."""

    pass


class TelemetryBufferFullError(LLMOpsError):
    """Raised when in-memory span buffer exceeds maximum capacity."""

    pass


class TelemetrySerializationError(LLMOpsError):
    """Raised when telemetry payload cannot be safely serialized to JSON."""

    pass


class TelemetryPersistenceError(LLMOpsError):
    """Raised when database batch write fails after retry exhaustion."""

    pass


class InvalidTelemetryPayloadError(LLMOpsError):
    """Raised when telemetry payload exceeds configured metadata bounds."""

    pass


class TelemetryPrivacyViolationError(LLMOpsError):
    """Raised when raw secret or forbidden payload is detected in telemetry."""

    pass
