"""
AegisAI — LLMOps Contracts & Data Model Unit Tests

Validates strongly-typed models, field validation, duration calculation,
and serialization for Spans, Traces, Events, and BufferMetrics.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from aegisai.llmops.contracts import (
    BufferMetrics,
    SpanRecord,
    SpanStatus,
    SpanType,
    TelemetryEventClassification,
    TraceContext,
)
from aegisai.llmops.events import TelemetryEventRecord


class TestLLMOpsContracts:
    """Test suite for LLMOps Pydantic data contracts."""

    def test_trace_context_initialization(self) -> None:
        ctx = TraceContext(
            trace_id="tr-12345",
            request_id="req-67890",
            run_id="run-abcde",
            tenant_id="ten-xyz",
            parent_span_id="span-parent",
        )
        assert ctx.trace_id == "tr-12345"
        assert ctx.request_id == "req-67890"
        assert ctx.run_id == "run-abcde"
        assert ctx.tenant_id == "ten-xyz"
        assert ctx.parent_span_id == "span-parent"

    def test_span_record_defaults_and_validation(self) -> None:
        start = datetime.now(UTC)
        end = start + timedelta(milliseconds=150)

        span = SpanRecord(
            trace_id="tr-test-01",
            request_id="req-test-01",
            span_name="model_reasoning",
            span_type=SpanType.LLM_INVOCATION,
            start_time=start,
            end_time=end,
            requested_model="meta-llama/llama-3.1-8b-instruct:free",
            actual_model="meta-llama/llama-3.1-8b-instruct",
            provider="openrouter",
            prompt_tokens=100,
            completion_tokens=50,
            total_tokens=150,
            cost_usd=0.00015,
        )

        assert span.span_id is not None
        assert span.duration_ms == 150
        assert span.status == SpanStatus.OK
        assert span.requested_model == "meta-llama/llama-3.1-8b-instruct:free"
        assert span.actual_model == "meta-llama/llama-3.1-8b-instruct"
        assert span.total_tokens == 150
        assert span.classification == TelemetryEventClassification.DEBUG

    def test_span_record_explicit_duration_override(self) -> None:
        span = SpanRecord(
            trace_id="tr-test-02",
            request_id="req-test-02",
            span_name="guardrail_eval",
            span_type=SpanType.INPUT_GUARDRAIL,
            duration_ms=42,
            status=SpanStatus.BLOCKED,
            error_code="PROMPT_INJECTION_DETECTED",
        )
        assert span.duration_ms == 42
        assert span.status == SpanStatus.BLOCKED
        assert span.error_code == "PROMPT_INJECTION_DETECTED"

    def test_telemetry_event_record_creation(self) -> None:
        evt = TelemetryEventRecord(
            trace_id="tr-evt-01",
            request_id="req-evt-01",
            run_id="run-evt-01",
            tenant_id="ten-evt-01",
            event_type="guardrail_violation",
            classification=TelemetryEventClassification.CRITICAL,
            attributes={"rule_id": "direct_injection_jailbreak", "severity": "CRITICAL"},
        )

        assert evt.event_id is not None
        assert evt.event_type == "guardrail_violation"
        assert evt.classification == TelemetryEventClassification.CRITICAL
        assert evt.attributes["rule_id"] == "direct_injection_jailbreak"

    def test_buffer_metrics_defaults(self) -> None:
        metrics = BufferMetrics()
        assert metrics.enqueued_count == 0
        assert metrics.persisted_count == 0
        assert metrics.dropped_debug_count == 0
        assert metrics.failed_write_count == 0
        assert metrics.queue_depth == 0
        assert metrics.last_flush_duration_ms == 0.0
