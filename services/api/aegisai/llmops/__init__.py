"""
AegisAI — LLMOps & Observability Package

Provides secret-safe, non-blocking telemetry ingestion, async span collection,
cryptographic privacy normalizers, and PostgreSQL batch persistence.
"""

from __future__ import annotations

from aegisai.llmops.collector import AsyncSpanBuffer, LLMOpsCollector
from aegisai.llmops.contracts import (
    BufferMetrics,
    SpanRecord,
    SpanStatus,
    SpanType,
    TelemetryEventClassification,
    TraceContext,
)
from aegisai.llmops.errors import (
    InvalidTelemetryPayloadError,
    LLMOpsError,
    TelemetryBufferFullError,
    TelemetryPersistenceError,
    TelemetryPrivacyViolationError,
    TelemetrySerializationError,
)
from aegisai.llmops.events import TelemetryEventRecord
from aegisai.llmops.privacy import (
    TelemetryDataClassification,
    TelemetryHasher,
    TelemetryPrivacyNormalizer,
)
from aegisai.llmops.repository import LLMOpsSpanRepository

__all__ = [
    "AsyncSpanBuffer",
    "BufferMetrics",
    "InvalidTelemetryPayloadError",
    "LLMOpsCollector",
    "LLMOpsError",
    "LLMOpsSpanRepository",
    "SpanRecord",
    "SpanStatus",
    "SpanType",
    "TelemetryBufferFullError",
    "TelemetryDataClassification",
    "TelemetryEventClassification",
    "TelemetryEventRecord",
    "TelemetryHasher",
    "TelemetryPersistenceError",
    "TelemetryPrivacyNormalizer",
    "TelemetryPrivacyViolationError",
    "TelemetrySerializationError",
    "TraceContext",
]
