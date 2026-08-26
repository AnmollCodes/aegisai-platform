"""
AegisAI — LLMOps Asynchronous Span Collector & Bounded Buffer

Implements non-blocking, secret-safe telemetry ingestion with:
- Bounded in-memory queue (fail-open for debug spans)
- Strict delivery preservation for critical/audit events
- Async background batch worker with exponential backoff retries
- Controlled graceful shutdown flush
"""

from __future__ import annotations

import asyncio
import contextlib
import time

from sqlalchemy.exc import DBAPIError, OperationalError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegisai.llmops.contracts import BufferMetrics, SpanRecord, TelemetryEventClassification
from aegisai.llmops.errors import TelemetryBufferFullError
from aegisai.llmops.events import TelemetryEventRecord
from aegisai.llmops.privacy import TelemetryPrivacyNormalizer
from aegisai.llmops.repository import LLMOpsSpanRepository
from aegisai.logging import get_logger

logger = get_logger(__name__)


class AsyncSpanBuffer:
    """Bounded in-memory queue for telemetry spans and events with drop policies."""

    def __init__(self, maxsize: int = 10_000) -> None:
        self._maxsize = maxsize
        self._queue: asyncio.Queue[SpanRecord | TelemetryEventRecord] = asyncio.Queue(
            maxsize=maxsize
        )
        self._enqueued_count = 0
        self._persisted_count = 0
        self._dropped_debug_count = 0
        self._failed_write_count = 0
        self._retry_count = 0
        self._last_flush_duration_ms = 0.0
        self._closed = False

    @property
    def maxsize(self) -> int:
        return self._maxsize

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    def get_metrics(self) -> BufferMetrics:
        """Return a snapshot of buffer counters and health metrics."""
        return BufferMetrics(
            enqueued_count=self._enqueued_count,
            persisted_count=self._persisted_count,
            dropped_debug_count=self._dropped_debug_count,
            failed_write_count=self._failed_write_count,
            retry_count=self._retry_count,
            queue_depth=self.queue_depth,
            last_flush_duration_ms=self._last_flush_duration_ms,
        )

    def enqueue(self, item: SpanRecord | TelemetryEventRecord) -> bool:
        """Enqueue an item into the buffer according to classification policy.

        Returns:
            True if enqueued, False if dropped under pressure.
        """
        if self._closed:
            logger.warning("llmops_buffer_enqueue_after_close", item_type=type(item).__name__)
            return False

        classification = item.classification

        try:
            self._queue.put_nowait(item)
            self._enqueued_count += 1
            return True
        except asyncio.QueueFull:
            if classification == TelemetryEventClassification.DEBUG:
                self._dropped_debug_count += 1
                logger.warning(
                    "llmops_debug_span_dropped_buffer_full",
                    queue_depth=self.queue_depth,
                    max_size=self._maxsize,
                )
                return False

            # Critical / Audit telemetry: buffer is full
            self._failed_write_count += 1
            logger.error(
                "llmops_critical_telemetry_buffer_overflow",
                event_type=getattr(item, "event_type", "span"),
                queue_depth=self.queue_depth,
            )
            msg = f"LLMOps buffer capacity ({self._maxsize}) exhausted for critical event."
            raise TelemetryBufferFullError(msg) from None

    def drain_batch(self, max_batch_size: int) -> list[SpanRecord | TelemetryEventRecord]:
        """Drain up to max_batch_size items without blocking."""
        batch: list[SpanRecord | TelemetryEventRecord] = []
        while len(batch) < max_batch_size and not self._queue.empty():
            try:
                batch.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        return batch

    def close(self) -> None:
        self._closed = True


class LLMOpsCollector:
    """Application-owned background collector that flushes telemetry to PostgreSQL."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        repository: LLMOpsSpanRepository | None = None,
        privacy_normalizer: TelemetryPrivacyNormalizer | None = None,
        *,
        buffer_max_size: int = 10_000,
        batch_size: int = 100,
        flush_interval_seconds: float = 1.0,
        max_retries: int = 3,
        capture_raw_payloads: bool = False,
    ) -> None:
        self.session_factory = session_factory
        self.repository = repository or LLMOpsSpanRepository()
        self.privacy = privacy_normalizer or TelemetryPrivacyNormalizer()
        self.buffer = AsyncSpanBuffer(maxsize=buffer_max_size)
        self.batch_size = batch_size
        self.flush_interval_seconds = flush_interval_seconds
        self.max_retries = max_retries
        self.capture_raw_payloads = capture_raw_payloads

        self._worker_task: asyncio.Task[None] | None = None
        self._running = False
        self._flush_event = asyncio.Event()

    async def start(self) -> None:
        """Start the background collector batch worker."""
        if self._running:
            return
        self._running = True
        self._worker_task = asyncio.create_task(
            self._batch_worker(), name="llmops_collector_worker"
        )
        logger.info(
            "llmops_collector_started",
            batch_size=self.batch_size,
            flush_interval=self.flush_interval_seconds,
        )

    async def stop(self, timeout_seconds: float = 5.0) -> None:
        """Stop the collector gracefully and flush remaining pending telemetry."""
        if not self._running:
            return

        logger.info("llmops_collector_stopping", remaining_queue=self.buffer.queue_depth)
        self._running = False
        self.buffer.close()
        self._flush_event.set()

        half_timeout = max(0.5, timeout_seconds / 2.0)

        # Allow background worker to finish its active in-flight batch write
        if self._worker_task:
            try:
                await asyncio.wait_for(self._worker_task, timeout=half_timeout)
            except (TimeoutError, asyncio.CancelledError):
                self._worker_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._worker_task
            self._worker_task = None

        # Trigger final drain and flush for anything remaining in the queue
        try:
            await asyncio.wait_for(self._flush_all_remaining(), timeout=half_timeout)
        except TimeoutError:
            logger.error(
                "llmops_collector_shutdown_timeout_exceeded",
                dropped_count=self.buffer.queue_depth,
            )

        logger.info("llmops_collector_stopped")

    def emit_span(self, span: SpanRecord) -> bool:
        """Sanitize and enqueue an operational span."""
        # Sanitize attributes before enqueuing
        sanitized_attrs = self.privacy.normalize_attributes(
            span.attributes,
            tenant_id=span.tenant_id,
            capture_raw_payloads=self.capture_raw_payloads,
        )
        sanitized_span = span.model_copy(update={"attributes": sanitized_attrs})
        enqueued = self.buffer.enqueue(sanitized_span)
        if self.buffer.queue_depth >= self.batch_size:
            self._flush_event.set()
        return enqueued

    def emit_event(self, event: TelemetryEventRecord) -> bool:
        """Sanitize and enqueue a point-in-time telemetry event."""
        sanitized_attrs = self.privacy.normalize_attributes(
            event.attributes,
            tenant_id=event.tenant_id,
            capture_raw_payloads=self.capture_raw_payloads,
        )
        sanitized_event = event.model_copy(update={"attributes": sanitized_attrs})
        enqueued = self.buffer.enqueue(sanitized_event)
        if self.buffer.queue_depth >= self.batch_size:
            self._flush_event.set()
        return enqueued

    def get_metrics(self) -> BufferMetrics:
        return self.buffer.get_metrics()

    async def _batch_worker(self) -> None:
        """Background loop draining the buffer periodically or on batch thresholds."""
        while self._running:
            try:
                try:
                    await asyncio.wait_for(
                        self._flush_event.wait(),
                        timeout=self.flush_interval_seconds,
                    )
                    self._flush_event.clear()
                except TimeoutError:
                    pass

                await self._flush_current_batch()

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("llmops_collector_worker_unhandled_exception", error=str(e))
                await asyncio.sleep(0.5)

    async def _flush_current_batch(self) -> None:
        """Drain and persist up to batch_size items."""
        batch = self.buffer.drain_batch(self.batch_size)
        if not batch:
            return

        spans = [item for item in batch if isinstance(item, SpanRecord)]
        events = [item for item in batch if isinstance(item, TelemetryEventRecord)]

        if not self.session_factory:
            # Without session_factory, records are accepted in-memory (e.g. offline unit testing)
            self.buffer._persisted_count += len(batch)
            for _ in range(len(batch)):
                self.buffer._queue.task_done()
            return

        start_time = time.perf_counter()
        attempt = 0
        backoff = 0.1

        while attempt <= self.max_retries:
            try:
                async with self.session_factory() as session, session.begin():
                    if spans:
                        await self.repository.batch_insert_spans(session, spans)
                    if events:
                        await self.repository.batch_insert_events(session, events)

                # Persisted successfully
                duration_ms = (time.perf_counter() - start_time) * 1000.0
                self.buffer._last_flush_duration_ms = duration_ms
                self.buffer._persisted_count += len(batch)
                for _ in range(len(batch)):
                    self.buffer._queue.task_done()
                return

            except (OperationalError, DBAPIError) as db_err:
                attempt += 1
                self.buffer._retry_count += 1
                if attempt > self.max_retries:
                    self.buffer._failed_write_count += len(batch)
                    logger.error(
                        "llmops_batch_flush_retry_exhausted",
                        batch_size=len(batch),
                        error=str(db_err),
                    )
                    for _ in range(len(batch)):
                        self.buffer._queue.task_done()
                    return

                logger.warning(
                    "llmops_batch_flush_retrying",
                    attempt=attempt,
                    backoff=backoff,
                    error=str(db_err),
                )
                await asyncio.sleep(backoff)
                backoff = min(2.0, backoff * 2.0)

            except Exception as unrecoverable_err:
                self.buffer._failed_write_count += len(batch)
                logger.error(
                    "llmops_batch_flush_unrecoverable_error",
                    batch_size=len(batch),
                    error=str(unrecoverable_err),
                )
                for _ in range(len(batch)):
                    self.buffer._queue.task_done()
                return

    async def _flush_all_remaining(self) -> None:
        """Drain and flush all remaining queued items during shutdown."""
        while not self.buffer._queue.empty():
            await self._flush_current_batch()
