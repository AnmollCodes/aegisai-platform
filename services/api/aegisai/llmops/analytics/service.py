"""
AegisAI — LLMOps Phase 7.4 Analytics Service

Orchestrates multi-dimensional analytics computation, rollup generation, and scoped queries:
- Enforces strict tenant isolation and parameterized authorization boundaries
- Dispatches periodic / on-demand rollup aggregations
- Coordinates queries across cost, latency, reliability, providers, models, tools, and RAG
"""

from __future__ import annotations

from datetime import datetime

from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.llmops.analytics.aggregator import RollupAggregator
from aegisai.llmops.analytics.contracts import (
    CostAggregate,
    GuardrailAggregate,
    LatencyAggregate,
    ModelHealthAggregate,
    ProviderHealthAggregate,
    RAGAggregate,
    ReliabilityAggregate,
    RollupRecord,
    TimeGranularity,
    ToolAggregate,
)
from aegisai.llmops.analytics.repository import LLMOpsAnalyticsRepository


class LLMOpsAnalyticsService:
    """Service layer for computing, persisting, and querying LLMOps analytics."""

    def __init__(
        self,
        repository: LLMOpsAnalyticsRepository | None = None,
        aggregator: RollupAggregator | None = None,
    ) -> None:
        self.repo = repository or LLMOpsAnalyticsRepository()
        self.aggregator = aggregator or RollupAggregator()

    async def compute_and_store_rollups(
        self,
        session: AsyncSession,
        window_start: datetime,
        window_end: datetime,
        granularity: TimeGranularity = TimeGranularity.HOUR,
        tenant_id: str | None = None,
    ) -> list[RollupRecord]:
        """Compute rollups for a designated time window and persist idempotently."""
        rollups = await self.aggregator.aggregate_window(
            session=session,
            window_start=window_start,
            window_end=window_end,
            granularity=granularity,
            tenant_id=tenant_id,
        )
        await self.repo.upsert_rollups(session, rollups)
        return rollups

    async def get_cost_summary(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        granularity: TimeGranularity = TimeGranularity.HOUR,
    ) -> CostAggregate:
        """Get cost and token consumption aggregate."""
        return await self.repo.get_cost_summary(
            session=session,
            start_time=start_time,
            end_time=end_time,
            tenant_id=tenant_id,
            granularity=granularity,
        )

    async def get_latency_summary(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        granularity: TimeGranularity = TimeGranularity.HOUR,
    ) -> LatencyAggregate:
        """Get latency percentiles and stage breakdown."""
        return await self.repo.get_latency_summary(
            session=session,
            start_time=start_time,
            end_time=end_time,
            tenant_id=tenant_id,
            granularity=granularity,
        )

    async def get_reliability_summary(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        granularity: TimeGranularity = TimeGranularity.HOUR,
    ) -> ReliabilityAggregate:
        """Get reliability stats and error counts."""
        return await self.repo.get_reliability_summary(
            session=session,
            start_time=start_time,
            end_time=end_time,
            tenant_id=tenant_id,
            granularity=granularity,
        )

    async def get_provider_health(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        provider: str | None = None,
    ) -> list[ProviderHealthAggregate]:
        """Get provider operational health summaries."""
        return await self.repo.get_provider_health(
            session=session,
            start_time=start_time,
            end_time=end_time,
            tenant_id=tenant_id,
            provider=provider,
        )

    async def get_model_health(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        requested_model: str | None = None,
    ) -> list[ModelHealthAggregate]:
        """Get model operational health summaries."""
        return await self.repo.get_model_health(
            session=session,
            start_time=start_time,
            end_time=end_time,
            tenant_id=tenant_id,
            requested_model=requested_model,
        )

    async def get_tool_health(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
        tool_name: str | None = None,
    ) -> list[ToolAggregate]:
        """Get tool execution summaries."""
        return await self.repo.get_tool_health(
            session=session,
            start_time=start_time,
            end_time=end_time,
            tenant_id=tenant_id,
            tool_name=tool_name,
        )

    async def get_rag_health(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
    ) -> RAGAggregate | None:
        """Get RAG retrieval and stage latency summaries."""
        return await self.repo.get_rag_health(
            session=session,
            start_time=start_time,
            end_time=end_time,
            tenant_id=tenant_id,
        )

    async def get_guardrail_summary(
        self,
        session: AsyncSession,
        start_time: datetime,
        end_time: datetime,
        tenant_id: str | None = None,
    ) -> GuardrailAggregate | None:
        """Get guardrail observational telemetry summary."""
        return await self.repo.get_guardrail_summary(
            session=session,
            start_time=start_time,
            end_time=end_time,
            tenant_id=tenant_id,
        )
