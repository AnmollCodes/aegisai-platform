"""
AegisAI — LLMOps Data Contracts & Typed Models

Defines Pydantic models for Spans, Traces, Events, and Buffer Metrics.
Ensures strong typing and data validation across the observability subsystem.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field, model_validator


class SpanType(StrEnum):
    """Categorization of operational spans across the execution graph."""

    HTTP_INGRESS = "http_ingress"
    INPUT_GUARDRAIL = "input_guardrail"
    AGENT_RUN = "agent_run"
    AGENT_STEP = "agent_step"
    LLM_INVOCATION = "llm_invocation"
    TOOL_GOVERNANCE = "tool_governance"
    TOOL_EXECUTION = "tool_execution"
    RAG_RETRIEVAL = "rag_retrieval"
    EMBEDDING = "embedding"
    RERANKING = "reranking"
    CONTEXT_GUARDRAIL = "context_guardrail"
    OUTPUT_GUARDRAIL = "output_guardrail"
    CITATION_VERIFICATION = "citation_verification"
    PERSISTENCE = "persistence"


class SpanStatus(StrEnum):
    """Execution status of an individual operational span."""

    OK = "ok"
    ERROR = "error"
    BLOCKED = "blocked"
    FALLBACK = "fallback"


class TelemetryEventClassification(StrEnum):
    """Delivery priority classification for telemetry events."""

    CRITICAL = "critical"  # Security/audit events; never silently dropped
    DEBUG = "debug"  # Diagnostic/timing spans; may be dropped under buffer pressure


class TraceContext(BaseModel):
    """Contextual correlation identifiers propagated across execution boundaries."""

    trace_id: str
    request_id: str
    run_id: str | None = None
    tenant_id: str | None = None
    parent_span_id: str | None = None


class SpanRecord(BaseModel):
    """Timed operational execution span stored in PostgreSQL."""

    span_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    trace_id: str
    parent_span_id: str | None = None
    request_id: str
    run_id: str | None = None
    tenant_id: str | None = None
    span_name: str
    span_type: SpanType
    start_time: datetime = Field(default_factory=lambda: datetime.now(UTC))
    end_time: datetime = Field(default_factory=lambda: datetime.now(UTC))
    duration_ms: int = 0
    status: SpanStatus = SpanStatus.OK
    error_code: str | None = None

    # Model Identity Dimensions
    requested_model: str | None = None
    actual_model: str | None = None
    provider: str | None = None
    provider_route: str | None = None
    fallback_used: bool = False

    # Token & Cost Accounting
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float | None = None

    # Secret-safe attributes
    attributes: dict[str, Any] = Field(default_factory=dict)
    classification: TelemetryEventClassification = TelemetryEventClassification.DEBUG

    @model_validator(mode="after")
    def compute_duration(self) -> SpanRecord:
        if self.duration_ms == 0 and self.start_time and self.end_time:
            diff = int((self.end_time - self.start_time).total_seconds() * 1000)
            self.duration_ms = max(0, diff)
        return self


class BufferMetrics(BaseModel):
    """Real-time observability metrics for the async telemetry collector."""

    enqueued_count: int = 0
    persisted_count: int = 0
    dropped_debug_count: int = 0
    failed_write_count: int = 0
    retry_count: int = 0
    queue_depth: int = 0
    last_flush_duration_ms: float = 0.0
