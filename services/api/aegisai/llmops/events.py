"""
AegisAI — LLMOps Point-in-Time Event Models

Defines strongly-typed point-in-time telemetry event records.
Supports explicit classification (CRITICAL vs DEBUG) for delivery guarantees.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from pydantic import BaseModel, Field

from aegisai.llmops.contracts import TelemetryEventClassification


class TelemetryEventRecord(BaseModel):
    """A point-in-time operational or security telemetry event."""

    event_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str
    request_id: str
    run_id: str | None = None
    tenant_id: str | None = None
    event_type: str  # e.g., 'guardrail_violation', 'provider_429', 'fallback_triggered'
    classification: TelemetryEventClassification = TelemetryEventClassification.DEBUG
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    attributes: dict[str, Any] = Field(default_factory=dict)
