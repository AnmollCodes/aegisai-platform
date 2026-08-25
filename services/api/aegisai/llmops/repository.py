"""
AegisAI — LLMOps PostgreSQL Repository

Provides idempotent, batch-optimized database persistence for Spans and Events.
Uses PostgreSQL-specific ON CONFLICT DO NOTHING to guarantee idempotent delivery.
"""

from __future__ import annotations

import uuid
from collections.abc import Sequence
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import LLMOpsEventModel, LLMOpsSpanModel
from aegisai.llmops.contracts import SpanRecord, SpanStatus, SpanType, TelemetryEventClassification
from aegisai.llmops.events import TelemetryEventRecord
from aegisai.logging import get_logger

logger = get_logger(__name__)


class LLMOpsSpanRepository:
    """Repository abstraction for LLMOps spans and telemetry events."""

    async def ensure_llmops_schema(self, session: AsyncSession) -> None:
        """Ensure the llmops schema exists in PostgreSQL."""
        await session.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))

    async def batch_insert_spans(
        self,
        session: AsyncSession,
        spans: Sequence[SpanRecord],
    ) -> int:
        """Batch insert spans with idempotency.

        Returns:
            Count of spans submitted in the batch.
        """
        if not spans:
            return 0

        span_dicts: list[dict[str, Any]] = []
        for s in spans:
            tenant_uuid = uuid.UUID(s.tenant_id) if s.tenant_id else None
            run_uuid = uuid.UUID(s.run_id) if s.run_id else None
            parent_uuid = uuid.UUID(s.parent_span_id) if s.parent_span_id else None
            span_uuid = uuid.UUID(s.span_id) if s.span_id else uuid.uuid4()

            span_dicts.append(
                {
                    "span_id": span_uuid,
                    "trace_id": s.trace_id,
                    "parent_span_id": parent_uuid,
                    "request_id": s.request_id,
                    "run_id": run_uuid,
                    "tenant_id": tenant_uuid,
                    "span_name": s.span_name,
                    "span_type": s.span_type.value
                    if isinstance(s.span_type, SpanType)
                    else str(s.span_type),
                    "start_time": s.start_time,
                    "end_time": s.end_time,
                    "duration_ms": s.duration_ms,
                    "status": s.status.value if isinstance(s.status, SpanStatus) else str(s.status),
                    "error_code": s.error_code,
                    "requested_model": s.requested_model,
                    "actual_model": s.actual_model,
                    "provider": s.provider,
                    "provider_route": s.provider_route,
                    "fallback_used": s.fallback_used,
                    "prompt_tokens": s.prompt_tokens,
                    "completion_tokens": s.completion_tokens,
                    "total_tokens": s.total_tokens,
                    "cost_usd": s.cost_usd,
                    "attributes": s.attributes or {},
                }
            )

        stmt = pg_insert(LLMOpsSpanModel).values(span_dicts)
        stmt = stmt.on_conflict_do_nothing(index_elements=["span_id", "start_time"])

        await session.execute(stmt)
        return len(span_dicts)

    async def batch_insert_events(
        self,
        session: AsyncSession,
        events: Sequence[TelemetryEventRecord],
    ) -> int:
        """Batch insert telemetry events with idempotency.

        Returns:
            Count of events submitted in the batch.
        """
        if not events:
            return 0

        event_dicts: list[dict[str, Any]] = []
        for e in events:
            tenant_uuid = uuid.UUID(e.tenant_id) if e.tenant_id else None
            run_uuid = uuid.UUID(e.run_id) if e.run_id else None
            event_uuid = uuid.UUID(e.event_id) if e.event_id else uuid.uuid4()

            event_dicts.append(
                {
                    "event_id": event_uuid,
                    "trace_id": e.trace_id,
                    "request_id": e.request_id,
                    "run_id": run_uuid,
                    "tenant_id": tenant_uuid,
                    "event_type": e.event_type,
                    "classification": e.classification.value
                    if isinstance(e.classification, TelemetryEventClassification)
                    else str(e.classification),
                    "timestamp": e.timestamp,
                    "attributes": e.attributes or {},
                }
            )

        stmt = pg_insert(LLMOpsEventModel).values(event_dicts)
        stmt = stmt.on_conflict_do_nothing(index_elements=["event_id"])

        await session.execute(stmt)
        return len(event_dicts)

    async def get_spans_by_trace_id(
        self,
        session: AsyncSession,
        trace_id: str,
        tenant_id: str | None = None,
    ) -> list[SpanRecord]:
        """Retrieve all spans for a correlated trace, optionally tenant-scoped."""
        query = sa.select(LLMOpsSpanModel).where(LLMOpsSpanModel.trace_id == trace_id)
        if tenant_id:
            query = query.where(LLMOpsSpanModel.tenant_id == uuid.UUID(tenant_id))
        query = query.order_by(LLMOpsSpanModel.start_time.asc())

        result = await session.execute(query)
        rows = result.scalars().all()

        return [
            SpanRecord(
                span_id=str(r.span_id),
                trace_id=r.trace_id,
                parent_span_id=str(r.parent_span_id) if r.parent_span_id else None,
                request_id=r.request_id,
                run_id=str(r.run_id) if r.run_id else None,
                tenant_id=str(r.tenant_id) if r.tenant_id else None,
                span_name=r.span_name,
                span_type=SpanType(r.span_type),
                start_time=r.start_time,
                end_time=r.end_time,
                duration_ms=r.duration_ms,
                status=SpanStatus(r.status),
                error_code=r.error_code,
                requested_model=r.requested_model,
                actual_model=r.actual_model,
                provider=r.provider,
                provider_route=r.provider_route,
                fallback_used=r.fallback_used,
                prompt_tokens=r.prompt_tokens,
                completion_tokens=r.completion_tokens,
                total_tokens=r.total_tokens,
                cost_usd=r.cost_usd,
                attributes=r.attributes or {},
            )
            for r in rows
        ]

    async def get_events_by_trace_id(
        self,
        session: AsyncSession,
        trace_id: str,
        tenant_id: str | None = None,
    ) -> list[TelemetryEventRecord]:
        """Retrieve all events for a correlated trace, optionally tenant-scoped."""
        query = sa.select(LLMOpsEventModel).where(LLMOpsEventModel.trace_id == trace_id)
        if tenant_id:
            query = query.where(LLMOpsEventModel.tenant_id == uuid.UUID(tenant_id))
        query = query.order_by(LLMOpsEventModel.timestamp.asc())

        result = await session.execute(query)
        rows = result.scalars().all()

        return [
            TelemetryEventRecord(
                event_id=str(r.event_id),
                trace_id=r.trace_id,
                request_id=r.request_id,
                run_id=str(r.run_id) if r.run_id else None,
                tenant_id=str(r.tenant_id) if r.tenant_id else None,
                event_type=r.event_type,
                classification=TelemetryEventClassification(r.classification),
                timestamp=r.timestamp,
                attributes=r.attributes or {},
            )
            for r in rows
        ]
