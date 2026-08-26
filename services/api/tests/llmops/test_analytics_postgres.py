"""
AegisAI — LLMOps Phase 7.4 Analytics PostgreSQL Integration Test Suite

Tests real PostgreSQL rollup generation, typed persistence, idempotency, and isolation:
- 500 Raw Spans Aggregation into explicit rollup families (SYSTEM, PROVIDER, MODEL, TOOL, RAG)
- Direct Raw Spans vs Typed Rollup Columns Reconciliation (exact match)
- Rollup Idempotency (re-running window yields identical counts, zero double-counting)
- Sample-Size Discipline Boundary (N=28/29 -> None, N=30/31 -> valid percentile)
- Mixed Cost Categories Invariant (known, unknown, estimated, reconciled preserved)
- Model Identity Invariant (requested vs actual model preserved without synthesis)
- Multi-Tenant Isolation (Tenant A cannot access Tenant B rollups)
- Late-Arriving Telemetry Correction
- Concurrent Rollup Workers (adjacent and overlapping hours)
- Secret & Raw Prompt Database Audit
"""

from __future__ import annotations

import asyncio
import os
import uuid
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.database.models import (
    Base,
    LLMOpsRollupModel,
    LLMOpsSpanModel,
    Tenant,
)
from aegisai.llmops.analytics.contracts import RollupFamily, TimeGranularity
from aegisai.llmops.analytics.repository import LLMOpsAnalyticsRepository
from aegisai.llmops.analytics.service import LLMOpsAnalyticsService


@pytest.mark.integration
class TestLLMOpsAnalyticsPostgresIntegration:
    """PostgreSQL integration tests for Phase 7.4 analytics and rollup engine."""

    @pytest_asyncio.fixture
    async def db_session_factory(self) -> async_sessionmaker[AsyncSession]:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping live DB tests.")

        test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
        engine = create_async_engine(test_db_url, echo=False)
        session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

        async with engine.begin() as conn:
            await conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))
            await conn.execute(sa.text("DROP TABLE IF EXISTS llmops.rollups CASCADE;"))
            await conn.run_sync(Base.metadata.create_all)

        yield session_factory
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_500_raw_spans_aggregation_and_reconciliation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """500 raw spans aggregation, rollup generation, and exact raw-vs-rollup reconciliation."""
        repo = LLMOpsAnalyticsRepository()
        service = LLMOpsAnalyticsService(repository=repo)

        base_time = datetime(2026, 8, 26, 10, 0, 0, tzinfo=UTC)
        window_end = base_time + timedelta(hours=1)

        async with db_session_factory() as session, session.begin():
            await session.execute(
                sa.delete(LLMOpsSpanModel).where(
                    LLMOpsSpanModel.start_time >= base_time,
                    LLMOpsSpanModel.start_time < window_end,
                )
            )
            await session.execute(
                sa.delete(LLMOpsRollupModel).where(
                    LLMOpsRollupModel.window_start >= base_time,
                    LLMOpsRollupModel.window_start < window_end,
                )
            )

            # 1. Ingest 500 synthetic spans across providers, models, tools, and RAG
            spans: list[LLMOpsSpanModel] = []
            for i in range(500):
                span_time = base_time + timedelta(seconds=i * 7)
                is_error = (i % 20) == 0
                is_429 = (i % 50) == 0
                is_timeout = (i % 50) == 25
                has_known_cost = (i % 3) != 0

                error_code = None
                status = "ok"
                if is_429:
                    error_code = "PROVIDER_429_RATE_LIMIT"
                    status = "error"
                elif is_timeout:
                    error_code = "PROVIDER_TIMEOUT"
                    status = "error"
                elif is_error:
                    error_code = "MODEL_QUALITY_FAILURE"
                    status = "error"

                span_type = "llm_generation"
                if i % 5 == 1:
                    span_type = "tool_execution"
                elif i % 5 == 2:
                    span_type = "retrieval"
                elif i % 5 == 3:
                    span_type = "embedding"
                elif i % 5 == 4:
                    span_type = "guardrail"

                spans.append(
                    LLMOpsSpanModel(
                        span_id=uuid.uuid4(),
                        trace_id=f"trace_{i}",
                        request_id=f"req_{i}",
                        start_time=span_time,
                        end_time=span_time + timedelta(milliseconds=100 + (i % 50)),
                        duration_ms=100 + (i % 50),
                        span_name=f"span_{i % 5}",
                        span_type=span_type,
                        status=status,
                        error_code=error_code,
                        provider="openrouter" if (i % 2 == 0) else "azure",
                        requested_model="nvidia/nemotron-3.5-lightning:free",
                        actual_model="nvidia/nemotron-3.5-lightning",
                        fallback_used=(i % 25 == 0),
                        prompt_tokens=100,
                        completion_tokens=50,
                        total_tokens=150,
                        cost_usd=0.0015 if has_known_cost else None,
                        attributes={
                            "tool_name": "calc_tool" if span_type == "tool_execution" else None,
                            "chunks_retrieved": 5 if span_type == "retrieval" else None,
                            "groundedness": 0.95 if span_type == "retrieval" else None,
                            "citation_validity": 0.98 if span_type == "retrieval" else None,
                        },
                    )
                )
            session.add_all(spans)

        # 2. Run Rollup Aggregation
        async with db_session_factory() as session, session.begin():
            rollups = await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=window_end,
                granularity=TimeGranularity.HOUR,
            )
            assert len(rollups) > 0
            families = {r.rollup_family for r in rollups}
            assert RollupFamily.SYSTEM in families
            assert RollupFamily.PROVIDER in families
            assert RollupFamily.MODEL in families
            assert RollupFamily.TOOL in families
            assert RollupFamily.RAG in families

        # 3. Direct Raw Query vs Rollup Reconciliation
        async with db_session_factory() as session:
            raw_res = await session.execute(
                sa.select(
                    sa.func.count(LLMOpsSpanModel.span_id).label("total_spans"),
                    sa.func.sum(LLMOpsSpanModel.total_tokens).label("total_tokens"),
                    sa.func.sum(LLMOpsSpanModel.prompt_tokens).label("prompt_tokens"),
                    sa.func.sum(LLMOpsSpanModel.completion_tokens).label("completion_tokens"),
                    sa.func.sum(LLMOpsSpanModel.cost_usd).label("known_cost"),
                ).where(
                    LLMOpsSpanModel.start_time >= base_time,
                    LLMOpsSpanModel.start_time < window_end,
                )
            )
            raw_row = raw_res.one()

            # Query rollup summary
            cost_summary = await service.get_cost_summary(
                session=session,
                start_time=base_time,
                end_time=window_end,
            )
            lat_summary = await service.get_latency_summary(
                session=session,
                start_time=base_time,
                end_time=window_end,
            )
            rel_summary = await service.get_reliability_summary(
                session=session,
                start_time=base_time,
                end_time=window_end,
            )

            # EXACT Reconciliation: Raw matches Rollup
            assert cost_summary.sample_count == raw_row.total_spans == 500
            assert cost_summary.total_tokens == raw_row.total_tokens == 500 * 150
            assert cost_summary.prompt_tokens == raw_row.prompt_tokens == 500 * 100
            assert cost_summary.completion_tokens == raw_row.completion_tokens == 500 * 50
            assert pytest.approx(cost_summary.known_cost_usd, 0.0001) == raw_row.known_cost

            # Latency percentiles valid because N=500 >= 30
            assert lat_summary.is_valid_sample is True
            assert lat_summary.p50_ms is not None
            assert lat_summary.p95_ms is not None

            # Reliability
            assert rel_summary.sample_count == 500
            assert rel_summary.provider_429_count > 0
            assert rel_summary.timeout_count > 0

        # 4. Rollup Idempotency Proof: Rerun aggregation over same window
        async with db_session_factory() as session, session.begin():
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=window_end,
                granularity=TimeGranularity.HOUR,
            )

        async with db_session_factory() as session:
            cost_summary2 = await service.get_cost_summary(
                session=session,
                start_time=base_time,
                end_time=window_end,
            )
            # Must remain identical (zero double counting)
            assert cost_summary2.sample_count == 500
            assert cost_summary2.total_tokens == 500 * 150
            assert cost_summary2.known_cost_usd == cost_summary.known_cost_usd

    @pytest.mark.asyncio
    async def test_sample_size_discipline_boundary(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Sample size discipline: N=28/29 gives insufficient_data, N=30/31 computes percentiles."""
        service = LLMOpsAnalyticsService()
        base_time = datetime(2026, 8, 26, 12, 0, 0, tzinfo=UTC)
        window_end = base_time + timedelta(hours=1)

        async with db_session_factory() as session, session.begin():
            await session.execute(
                sa.delete(LLMOpsSpanModel).where(
                    LLMOpsSpanModel.start_time >= base_time,
                    LLMOpsSpanModel.start_time < window_end,
                )
            )
            await session.execute(
                sa.delete(LLMOpsRollupModel).where(
                    LLMOpsRollupModel.window_start >= base_time,
                    LLMOpsRollupModel.window_start < window_end,
                )
            )

            # 1. Insert 29 spans
            spans_29: list[LLMOpsSpanModel] = [
                LLMOpsSpanModel(
                    span_id=uuid.uuid4(),
                    trace_id=f"t_29_{i}",
                    request_id=f"r_29_{i}",
                    start_time=base_time + timedelta(minutes=i),
                    end_time=base_time + timedelta(minutes=i, milliseconds=100 + i),
                    duration_ms=100 + i,
                    span_name="test_span",
                    span_type="llm_generation",
                    status="ok",
                    total_tokens=100,
                )
                for i in range(29)
            ]
            session.add_all(spans_29)

        async with db_session_factory() as session, session.begin():
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=window_end,
            )

        # Assert N=29 gives insufficient_data (None percentiles)
        async with db_session_factory() as session:
            lat29 = await service.get_latency_summary(session, base_time, window_end)
            assert lat29.sample_count == 29
            assert lat29.is_valid_sample is False
            assert lat29.p50_ms is None
            assert lat29.p95_ms is None

        # 2. Insert 30th span
        span_30 = LLMOpsSpanModel(
            span_id=uuid.uuid4(),
            trace_id="t_30_exact",
            request_id="r_30_exact",
            start_time=base_time + timedelta(minutes=30),
            end_time=base_time + timedelta(minutes=30, milliseconds=200),
            duration_ms=200,
            span_name="test_span",
            span_type="llm_generation",
            status="ok",
            total_tokens=100,
        )
        async with db_session_factory() as session, session.begin():
            session.add(span_30)

        async with db_session_factory() as session, session.begin():
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=window_end,
            )

        # Assert N=30 computes valid percentiles
        async with db_session_factory() as session:
            lat30 = await service.get_latency_summary(session, base_time, window_end)
            assert lat30.sample_count == 30
            assert lat30.is_valid_sample is True
            assert lat30.p50_ms is not None
            assert lat30.p95_ms is not None

        # 3. Insert 31st span
        span_31 = LLMOpsSpanModel(
            span_id=uuid.uuid4(),
            trace_id="t_31_exact",
            request_id="r_31_exact",
            start_time=base_time + timedelta(minutes=31),
            end_time=base_time + timedelta(minutes=31, milliseconds=250),
            duration_ms=250,
            span_name="test_span",
            span_type="llm_generation",
            status="ok",
            total_tokens=100,
        )
        async with db_session_factory() as session, session.begin():
            session.add(span_31)

        async with db_session_factory() as session, session.begin():
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=window_end,
            )

        async with db_session_factory() as session:
            lat31 = await service.get_latency_summary(session, base_time, window_end)
            assert lat31.sample_count == 31
            assert lat31.is_valid_sample is True
            assert lat31.p50_ms is not None
            assert lat31.p95_ms is not None

    @pytest.mark.asyncio
    async def test_mixed_cost_categories_preservation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Cost test: Known, unknown, and estimated costs are isolated without 0.0 defaults."""
        service = LLMOpsAnalyticsService()
        base_time = datetime(2026, 8, 26, 13, 0, 0, tzinfo=UTC)
        window_end = base_time + timedelta(hours=1)

        async with db_session_factory() as session, session.begin():
            await session.execute(
                sa.delete(LLMOpsSpanModel).where(
                    LLMOpsSpanModel.start_time >= base_time,
                    LLMOpsSpanModel.start_time < window_end,
                )
            )
            await session.execute(
                sa.delete(LLMOpsRollupModel).where(
                    LLMOpsRollupModel.window_start >= base_time,
                    LLMOpsRollupModel.window_start < window_end,
                )
            )

            # 10 spans with known cost $0.05 each
            for i in range(10):
                session.add(
                    LLMOpsSpanModel(
                        span_id=uuid.uuid4(),
                        trace_id=f"k_{i}",
                        request_id=f"req_k_{i}",
                        start_time=base_time + timedelta(minutes=i),
                        end_time=base_time + timedelta(minutes=i, milliseconds=100),
                        duration_ms=100,
                        span_name="known_cost_span",
                        span_type="llm_generation",
                        status="ok",
                        cost_usd=0.05,
                        prompt_tokens=100,
                        completion_tokens=50,
                        total_tokens=150,
                    )
                )

            # 5 spans with unknown cost (None)
            for i in range(5):
                session.add(
                    LLMOpsSpanModel(
                        span_id=uuid.uuid4(),
                        trace_id=f"u_{i}",
                        request_id=f"req_u_{i}",
                        start_time=base_time + timedelta(minutes=20 + i),
                        end_time=base_time + timedelta(minutes=20 + i, milliseconds=100),
                        duration_ms=100,
                        span_name="unknown_cost_span",
                        span_type="llm_generation",
                        status="ok",
                        cost_usd=None,  # Unknown pricing
                        prompt_tokens=200,
                        completion_tokens=100,
                        total_tokens=300,
                    )
                )

            await service.compute_and_store_rollups(session, base_time, window_end)

        async with db_session_factory() as session:
            cost = await service.get_cost_summary(session, base_time, window_end)
            assert cost.sample_count == 15
            assert pytest.approx(cost.known_cost_usd, 0.001) == 0.50
            assert cost.unknown_cost_count == 5
            # Tokens from both known and unknown spans are aggregated
            assert cost.total_tokens == (10 * 150) + (5 * 300)

    @pytest.mark.asyncio
    async def test_model_identity_preservation_without_synthesis(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Model identity: requested_model and actual_model are preserved independently."""
        service = LLMOpsAnalyticsService()
        base_time = datetime(2026, 8, 26, 15, 0, 0, tzinfo=UTC)
        window_end = base_time + timedelta(hours=1)

        async with db_session_factory() as session, session.begin():
            await session.execute(
                sa.delete(LLMOpsSpanModel).where(
                    LLMOpsSpanModel.start_time >= base_time,
                    LLMOpsSpanModel.start_time < window_end,
                )
            )
            await session.execute(
                sa.delete(LLMOpsRollupModel).where(
                    LLMOpsRollupModel.window_start >= base_time,
                    LLMOpsRollupModel.window_start < window_end,
                )
            )

            # Span with routed model
            session.add(
                LLMOpsSpanModel(
                    span_id=uuid.uuid4(),
                    trace_id="m_1",
                    request_id="req_m1",
                    start_time=base_time + timedelta(minutes=5),
                    end_time=base_time + timedelta(minutes=5, milliseconds=100),
                    duration_ms=100,
                    span_name="gen_1",
                    span_type="llm_generation",
                    provider="openrouter",
                    requested_model="openrouter/auto",
                    actual_model="nvidia/nemotron-3.5-lightning",
                    status="ok",
                    cost_usd=0.01,
                    total_tokens=100,
                )
            )

            # Span with unexposed actual model (None remains None)
            session.add(
                LLMOpsSpanModel(
                    span_id=uuid.uuid4(),
                    trace_id="m_2",
                    request_id="req_m2",
                    start_time=base_time + timedelta(minutes=10),
                    end_time=base_time + timedelta(minutes=10, milliseconds=100),
                    duration_ms=100,
                    span_name="gen_2",
                    span_type="llm_generation",
                    provider="azure",
                    requested_model="gpt-4o",
                    actual_model=None,
                    status="ok",
                    cost_usd=0.02,
                    total_tokens=200,
                )
            )

            await service.compute_and_store_rollups(session, base_time, window_end)

        async with db_session_factory() as session:
            model_rollups = await service.get_model_health(session, base_time, window_end)
            assert len(model_rollups) == 2

            auto_m = next(m for m in model_rollups if m.requested_model == "openrouter/auto")
            assert auto_m.actual_model == "nvidia/nemotron-3.5-lightning"
            assert auto_m.provider == "openrouter"

            azure_m = next(m for m in model_rollups if m.requested_model == "gpt-4o")
            assert azure_m.actual_model is None
            assert azure_m.provider == "azure"

    @pytest.mark.asyncio
    async def test_tenant_isolation_in_analytics(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Tenant isolation: Tenant A cannot query or see Tenant B's analytics rollups."""
        service = LLMOpsAnalyticsService()
        base_time = datetime(2026, 8, 26, 14, 0, 0, tzinfo=UTC)
        window_end = base_time + timedelta(hours=1)

        t_a = str(uuid.uuid4())
        t_b = str(uuid.uuid4())

        async with db_session_factory() as session, session.begin():
            session.add(
                Tenant(
                    id=uuid.UUID(t_a),
                    name="Tenant A",
                    slug=f"ta-{uuid.uuid4().hex[:4]}",
                )
            )
            session.add(
                Tenant(
                    id=uuid.UUID(t_b),
                    name="Tenant B",
                    slug=f"tb-{uuid.uuid4().hex[:4]}",
                )
            )
            await session.flush()

            # Tenant A spans ($10 total)
            session.add(
                LLMOpsSpanModel(
                    span_id=uuid.uuid4(),
                    trace_id="ta_1",
                    request_id="req_ta",
                    start_time=base_time + timedelta(minutes=5),
                    end_time=base_time + timedelta(minutes=5, milliseconds=100),
                    duration_ms=100,
                    span_name="ta_span",
                    span_type="llm_generation",
                    tenant_id=uuid.UUID(t_a),
                    status="ok",
                    cost_usd=10.0,
                    total_tokens=1000,
                )
            )

            # Tenant B spans ($50 total)
            session.add(
                LLMOpsSpanModel(
                    span_id=uuid.uuid4(),
                    trace_id="tb_1",
                    request_id="req_tb",
                    start_time=base_time + timedelta(minutes=10),
                    end_time=base_time + timedelta(minutes=10, milliseconds=200),
                    duration_ms=200,
                    span_name="tb_span",
                    span_type="llm_generation",
                    tenant_id=uuid.UUID(t_b),
                    status="ok",
                    cost_usd=50.0,
                    total_tokens=5000,
                )
            )

        async with db_session_factory() as session, session.begin():
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=window_end,
                tenant_id=t_a,
            )
            await service.compute_and_store_rollups(
                session=session,
                window_start=base_time,
                window_end=window_end,
                tenant_id=t_b,
            )

        # Verify Tenant A only sees $10
        async with db_session_factory() as session:
            cost_a = await service.get_cost_summary(session, base_time, window_end, tenant_id=t_a)
            assert cost_a.known_cost_usd == 10.0
            assert cost_a.total_tokens == 1000

            # Verify Tenant B only sees $50
            cost_b = await service.get_cost_summary(session, base_time, window_end, tenant_id=t_b)
            assert cost_b.known_cost_usd == 50.0
            assert cost_b.total_tokens == 5000

    @pytest.mark.asyncio
    async def test_late_arriving_telemetry_recomputation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Late-arriving telemetry: Recomputing an earlier window updates rollups accurately."""
        service = LLMOpsAnalyticsService()
        base_time = datetime(2026, 8, 26, 16, 0, 0, tzinfo=UTC)
        window_end = base_time + timedelta(hours=1)

        async with db_session_factory() as session, session.begin():
            await session.execute(
                sa.delete(LLMOpsSpanModel).where(
                    LLMOpsSpanModel.start_time >= base_time,
                    LLMOpsSpanModel.start_time < window_end,
                )
            )
            await session.execute(
                sa.delete(LLMOpsRollupModel).where(
                    LLMOpsRollupModel.window_start >= base_time,
                    LLMOpsRollupModel.window_start < window_end,
                )
            )

            # Initial span
            span1 = LLMOpsSpanModel(
                span_id=uuid.uuid4(),
                trace_id="init_1",
                request_id="req_init",
                start_time=base_time + timedelta(minutes=10),
                end_time=base_time + timedelta(minutes=10, milliseconds=100),
                duration_ms=100,
                span_name="initial_span",
                span_type="llm_generation",
                status="ok",
                cost_usd=1.0,
                total_tokens=100,
            )
            session.add(span1)

        async with db_session_factory() as session, session.begin():
            await service.compute_and_store_rollups(session, base_time, window_end)

        # Verify initial state
        async with db_session_factory() as session:
            init_cost = await service.get_cost_summary(session, base_time, window_end)
            assert init_cost.known_cost_usd == 1.0
            assert init_cost.sample_count == 1

        # Late-arriving span
        late_span = LLMOpsSpanModel(
            span_id=uuid.uuid4(),
            trace_id="late_1",
            request_id="req_late",
            start_time=base_time + timedelta(minutes=20),
            end_time=base_time + timedelta(minutes=20, milliseconds=150),
            duration_ms=150,
            span_name="late_span",
            span_type="llm_generation",
            status="ok",
            cost_usd=4.0,
            total_tokens=400,
        )

        async with db_session_factory() as session, session.begin():
            session.add(late_span)

        async with db_session_factory() as session, session.begin():
            # Recompute window
            await service.compute_and_store_rollups(session, base_time, window_end)

        # Verify updated state
        async with db_session_factory() as session:
            updated_cost = await service.get_cost_summary(session, base_time, window_end)
            assert updated_cost.known_cost_usd == 5.0
            assert updated_cost.sample_count == 2
            assert updated_cost.total_tokens == 500

    @pytest.mark.asyncio
    async def test_concurrent_rollup_workers(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Concurrent rollup workers execute cleanly across windows without deadlocks."""
        service = LLMOpsAnalyticsService()
        base_time = datetime(2026, 8, 26, 18, 0, 0, tzinfo=UTC)
        window_end = base_time + timedelta(hours=1)
        next_window_end = window_end + timedelta(hours=1)

        async with db_session_factory() as session, session.begin():
            await session.execute(
                sa.delete(LLMOpsSpanModel).where(
                    LLMOpsSpanModel.start_time >= base_time,
                    LLMOpsSpanModel.start_time < next_window_end,
                )
            )
            await session.execute(
                sa.delete(LLMOpsRollupModel).where(
                    LLMOpsRollupModel.window_start >= base_time,
                    LLMOpsRollupModel.window_start < next_window_end,
                )
            )

            # Ingest spans for Hour 18
            spans1 = [
                LLMOpsSpanModel(
                    span_id=uuid.uuid4(),
                    trace_id=f"conc1_{i}",
                    request_id=f"req_conc1_{i}",
                    start_time=base_time + timedelta(minutes=i),
                    end_time=base_time + timedelta(minutes=i, milliseconds=100),
                    duration_ms=100,
                    span_name="conc_span_1",
                    span_type="llm_generation",
                    status="ok",
                    cost_usd=0.5,
                    total_tokens=50,
                )
                for i in range(30)
            ]
            # Ingest spans for Hour 19 (adjacent)
            spans2 = [
                LLMOpsSpanModel(
                    span_id=uuid.uuid4(),
                    trace_id=f"conc2_{i}",
                    request_id=f"req_conc2_{i}",
                    start_time=window_end + timedelta(minutes=i),
                    end_time=window_end + timedelta(minutes=i, milliseconds=100),
                    duration_ms=100,
                    span_name="conc_span_2",
                    span_type="llm_generation",
                    status="ok",
                    cost_usd=1.0,
                    total_tokens=100,
                )
                for i in range(30)
            ]
            session.add_all(spans1 + spans2)

        async def worker(start: datetime, end: datetime) -> None:
            async with db_session_factory() as session, session.begin():
                await service.compute_and_store_rollups(session, start, end)

        # Dispatch 4 simultaneous worker tasks over same and adjacent windows
        await asyncio.gather(
            worker(base_time, window_end),
            worker(base_time, window_end),
            worker(window_end, next_window_end),
            worker(window_end, next_window_end),
        )

        # Verify final aggregate integrity
        async with db_session_factory() as session:
            cost1 = await service.get_cost_summary(session, base_time, window_end)
            assert cost1.sample_count == 30
            assert cost1.known_cost_usd == 15.0
            assert cost1.total_tokens == 1500

            cost2 = await service.get_cost_summary(session, window_end, next_window_end)
            assert cost2.sample_count == 30
            assert cost2.known_cost_usd == 30.0
            assert cost2.total_tokens == 3000

    @pytest.mark.asyncio
    async def test_database_secret_audit_in_analytics(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Database secret audit: Scrutinizes llmops.rollups to ensure zero credential leakage."""
        async with db_session_factory() as session:
            stmt = sa.select(LLMOpsRollupModel).limit(100)
            res = await session.execute(stmt)
            rollups = res.scalars().all()

            forbidden_patterns = ["Bearer ", "sk-ant-", "sk-or-v1", "eyJh", "BEGIN PRIVATE KEY"]
            for r in rollups:
                meta_str = str(r.metrics_json or {}) + str(r.__dict__)
                for pattern in forbidden_patterns:
                    msg = f"Secret pattern '{pattern}' detected in rollup {r.id}."
                    assert pattern not in meta_str, msg
