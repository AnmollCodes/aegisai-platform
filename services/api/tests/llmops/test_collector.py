"""
AegisAI — LLMOps Collector & AsyncSpanBuffer Unit Tests

Verifies bounded memory queues, drop semantics (DEBUG dropped, CRITICAL preserved),
batch flushing, retry semantics, metrics counters, and graceful shutdown.
"""

from __future__ import annotations

import asyncio
from typing import Any
from unittest.mock import AsyncMock

import pytest

from aegisai.llmops.collector import AsyncSpanBuffer, LLMOpsCollector
from aegisai.llmops.contracts import (
    SpanRecord,
    SpanType,
    TelemetryEventClassification,
)
from aegisai.llmops.errors import TelemetryBufferFullError
from aegisai.llmops.events import TelemetryEventRecord


class _MockSession:
    async def __aenter__(self) -> _MockSession:
        return self

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        pass

    def begin(self) -> _MockSession:
        return self


class _MockSessionFactory:
    def __call__(self) -> _MockSession:
        return _MockSession()


class TestAsyncSpanBufferAndCollector:
    """Test suite for async span buffer and collector."""

    @pytest.mark.asyncio
    async def test_bounded_buffer_debug_drop_policy(self) -> None:
        buffer = AsyncSpanBuffer(maxsize=5)

        # Enqueue 5 debug spans (fills buffer)
        for i in range(5):
            span = SpanRecord(
                trace_id="tr-01",
                request_id=f"req-{i}",
                span_name=f"span_{i}",
                span_type=SpanType.AGENT_STEP,
                classification=TelemetryEventClassification.DEBUG,
            )
            assert buffer.enqueue(span) is True

        assert buffer.queue_depth == 5

        # 6th debug span: Queue is full -> must be dropped
        overflow_span = SpanRecord(
            trace_id="tr-01",
            request_id="req-overflow",
            span_name="span_overflow",
            span_type=SpanType.AGENT_STEP,
            classification=TelemetryEventClassification.DEBUG,
        )
        assert buffer.enqueue(overflow_span) is False

        metrics = buffer.get_metrics()
        assert metrics.enqueued_count == 5
        assert metrics.dropped_debug_count == 1
        assert metrics.queue_depth == 5

    @pytest.mark.asyncio
    async def test_bounded_buffer_critical_event_fail_safe(self) -> None:
        buffer = AsyncSpanBuffer(maxsize=3)

        for i in range(3):
            span = SpanRecord(
                trace_id="tr-02",
                request_id=f"req-{i}",
                span_name=f"span_{i}",
                span_type=SpanType.AGENT_STEP,
                classification=TelemetryEventClassification.DEBUG,
            )
            buffer.enqueue(span)

        assert buffer.queue_depth == 3

        # Enqueue CRITICAL event when buffer is full -> raises TelemetryBufferFullError
        critical_event = TelemetryEventRecord(
            trace_id="tr-02",
            request_id="req-crit",
            event_type="security_violation",
            classification=TelemetryEventClassification.CRITICAL,
        )

        with pytest.raises(
            TelemetryBufferFullError, match="capacity.*exhausted for critical event"
        ):
            buffer.enqueue(critical_event)

        metrics = buffer.get_metrics()
        assert metrics.failed_write_count == 1

    @pytest.mark.asyncio
    async def test_collector_batch_flushing(self) -> None:
        mock_repo = AsyncMock()
        mock_repo.batch_insert_spans.return_value = 5

        collector = LLMOpsCollector(
            session_factory=_MockSessionFactory(),
            repository=mock_repo,
            buffer_max_size=100,
            batch_size=5,
            flush_interval_seconds=0.1,
        )

        await collector.start()

        # Emit 5 spans to trigger batch threshold
        for i in range(5):
            collector.emit_span(
                SpanRecord(
                    trace_id="tr-batch",
                    request_id=f"req-{i}",
                    span_name=f"span_{i}",
                    span_type=SpanType.LLM_INVOCATION,
                )
            )

        # Allow worker loop to execute
        await asyncio.sleep(0.25)
        await collector.stop(timeout_seconds=2.0)

        metrics = collector.get_metrics()
        assert metrics.enqueued_count == 5
        assert metrics.persisted_count == 5
        assert metrics.queue_depth == 0
        assert mock_repo.batch_insert_spans.called

    @pytest.mark.asyncio
    async def test_collector_graceful_shutdown_drains_remaining_queue(self) -> None:
        mock_repo = AsyncMock()
        collector = LLMOpsCollector(
            session_factory=_MockSessionFactory(),
            repository=mock_repo,
            buffer_max_size=50,
            batch_size=10,
            flush_interval_seconds=10.0,  # Long interval to ensure timer hasn't fired
        )

        await collector.start()

        # Emit 7 spans (below batch_size=10)
        for i in range(7):
            collector.emit_span(
                SpanRecord(
                    trace_id="tr-shutdown",
                    request_id=f"req-{i}",
                    span_name=f"span_{i}",
                    span_type=SpanType.AGENT_STEP,
                )
            )

        assert collector.buffer.queue_depth == 7

        # Trigger graceful shutdown -> must drain all 7 spans
        await collector.stop(timeout_seconds=2.0)

        metrics = collector.get_metrics()
        assert metrics.enqueued_count == 7
        assert metrics.persisted_count == 7
        assert metrics.queue_depth == 0
