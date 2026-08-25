"""
AegisAI — Guardrails Domain Enums

Defines strongly typed enumerations for decisions, severity levels,
guard types, subject types, action types, transformations, and rollout modes.
"""

from __future__ import annotations

from enum import StrEnum


class GuardrailDecision(StrEnum):
    """Lifecycle decisions emitted by a guardrail policy evaluation."""

    ALLOW = "allow"  # Proceed unchanged
    FLAG = "flag"  # Proceed with audit telemetry
    SANITIZE = "sanitize"  # Proceed with explicitly transformed payload
    BLOCK = "block"  # Terminate action immediately


class GuardrailSeverity(StrEnum):
    """Severity classification for guardrail policy violations."""

    INFO = "info"
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    CRITICAL = "critical"


class TransformationType(StrEnum):
    """Explicit semantic transformation types for payload sanitization."""

    NONE = "none"
    REDACT_SECRET = "redact_secret"  # noqa: S105
    REDACT_PII = "redact_pii"
    NORMALIZE_INPUT = "normalize_input"
    REMOVE_UNSAFE_MARKUP = "remove_unsafe_markup"


class GuardrailType(StrEnum):
    """Functional categories of guardrail components."""

    INPUT = "input"
    RETRIEVAL = "retrieval"
    OUTPUT = "output"
    TOOL = "tool"
    CONTEXT = "context"
    DLP = "dlp"


class SubjectType(StrEnum):
    """Semantic entity type evaluated by a guardrail."""

    REQUEST = "request"
    MESSAGE = "message"
    DOCUMENT = "document"
    CHUNK = "chunk"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    MODEL_OUTPUT = "model_output"
    RESPONSE = "response"


class ActionType(StrEnum):
    """Semantic action being executed on or with the evaluated payload."""

    READ = "read"
    GENERATE = "generate"
    EXECUTE = "execute"
    RETURN = "return"
    STORE = "store"
    UNKNOWN = "unknown"


class RolloutMode(StrEnum):
    """Operational mode controlling policy enforcement behavior."""

    OFF = "off"  # Bypass guardrail evaluation
    SHADOW = "shadow"  # Evaluate & log telemetry, but never block or mutate
    ENFORCE = "enforce"  # Actively enforce policy decisions (BLOCK / SANITIZE)
