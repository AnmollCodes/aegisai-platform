"""
AegisAI — LLMOps PostgreSQL Integration Test Suite

Verifies live PostgreSQL schema creation, batch span insertion, idempotency,
cross-tenant isolation, synthetic secret safety in DB rows, and high-concurrency throughput.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from datetime import UTC, datetime, timedelta

import pytest
import pytest_asyncio
import sqlalchemy as sa
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from aegisai.database.models import Base
from aegisai.llmops.collector import LLMOpsCollector
from aegisai.llmops.contracts import (
    SpanRecord,
    SpanType,
    TelemetryEventClassification,
)
from aegisai.llmops.events import TelemetryEventRecord
from aegisai.llmops.repository import LLMOpsSpanRepository


@pytest.mark.integration
class TestLLMOpsPostgresIntegration:
    """Live PostgreSQL integration test suite for LLMOps telemetry."""

    @pytest_asyncio.fixture
    async def db_session_factory(self) -> async_sessionmaker[AsyncSession]:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping live DB tests.")

        test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
        engine = create_async_engine(test_db_url, echo=False)
        session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

        # Create llmops schema and tables if not exist
        async with engine.begin() as conn:
            await conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))
            await conn.run_sync(Base.metadata.create_all)

        yield session_factory
        await engine.dispose()

    @pytest.mark.asyncio
    async def test_live_batch_span_and_event_persistence(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        repo = LLMOpsSpanRepository()
        trace_id = f"tr-live-{uuid.uuid4().hex[:8]}"
        tenant_id = str(uuid.uuid4())

        start = datetime.now(UTC)
        end = start + timedelta(milliseconds=75)

        spans = [
            SpanRecord(
                trace_id=trace_id,
                request_id=f"req-{i}",
                tenant_id=tenant_id,
                span_name=f"test_span_{i}",
                span_type=SpanType.AGENT_STEP,
                start_time=start,
                end_time=end,
                duration_ms=75,
                prompt_tokens=50,
                completion_tokens=25,
                total_tokens=75,
                cost_usd=0.0001,
                attributes={"step_index": i, "diagnostic": f"step {i} ok"},
            )
            for i in range(5)
        ]

        events = [
            TelemetryEventRecord(
                trace_id=trace_id,
                request_id="req-evt",
                tenant_id=tenant_id,
                event_type="policy_evaluation",
                classification=TelemetryEventClassification.CRITICAL,
                attributes={"action": "ALLOW", "rules_evaluated": 12},
            )
        ]

        async with db_session_factory() as session, session.begin():
            inserted_spans = await repo.batch_insert_spans(session, spans)
            inserted_events = await repo.batch_insert_events(session, events)

        assert inserted_spans == 5
        assert inserted_events == 1

        # Query back and verify persisted records
        async with db_session_factory() as session:
            retrieved_spans = await repo.get_spans_by_trace_id(
                session, trace_id=trace_id, tenant_id=tenant_id
            )
            retrieved_events = await repo.get_events_by_trace_id(
                session, trace_id=trace_id, tenant_id=tenant_id
            )

        assert len(retrieved_spans) == 5
        assert retrieved_spans[0].trace_id == trace_id
        assert retrieved_spans[0].total_tokens == 75
        assert len(retrieved_events) == 1
        assert retrieved_events[0].event_type == "policy_evaluation"

    @pytest.mark.asyncio
    async def test_live_idempotent_duplicate_protection(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        repo = LLMOpsSpanRepository()
        trace_id = f"tr-idemp-{uuid.uuid4().hex[:8]}"
        span_id = str(uuid.uuid4())
        start_time = datetime.now(UTC)

        span = SpanRecord(
            span_id=span_id,
            trace_id=trace_id,
            request_id="req-idemp",
            span_name="duplicate_check",
            span_type=SpanType.LLM_INVOCATION,
            start_time=start_time,
            end_time=start_time + timedelta(milliseconds=50),
            duration_ms=50,
        )

        async with db_session_factory() as session, session.begin():
            # First insert
            await repo.batch_insert_spans(session, [span])
            # Duplicate insert (must not raise IntegrityError due to ON CONFLICT DO NOTHING)
            await repo.batch_insert_spans(session, [span])

        # Verify only 1 row exists
        async with db_session_factory() as session:
            rows = await repo.get_spans_by_trace_id(session, trace_id=trace_id)
            assert len(rows) == 1
            assert rows[0].span_id == span_id

    @pytest.mark.asyncio
    async def test_live_cross_tenant_isolation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        repo = LLMOpsSpanRepository()
        trace_id = f"tr-iso-{uuid.uuid4().hex[:8]}"
        tenant_alpha = str(uuid.uuid4())
        tenant_beta = str(uuid.uuid4())

        span_alpha = SpanRecord(
            trace_id=trace_id,
            request_id="req-alpha",
            tenant_id=tenant_alpha,
            span_name="alpha_confidential_step",
            span_type=SpanType.AGENT_STEP,
        )

        async with db_session_factory() as session, session.begin():
            await repo.batch_insert_spans(session, [span_alpha])

        # Tenant Beta querying Tenant Alpha's trace must return 0 records
        async with db_session_factory() as session:
            spans_for_beta = await repo.get_spans_by_trace_id(
                session, trace_id=trace_id, tenant_id=tenant_beta
            )
            spans_for_alpha = await repo.get_spans_by_trace_id(
                session, trace_id=trace_id, tenant_id=tenant_alpha
            )

        assert len(spans_for_beta) == 0
        assert len(spans_for_alpha) == 1

    @pytest.mark.asyncio
    async def test_live_secret_safety_database_audit(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify that synthetic secrets never enter the live PostgreSQL database table."""
        collector = LLMOpsCollector(
            session_factory=db_session_factory,
            buffer_max_size=100,
            batch_size=10,
            flush_interval_seconds=0.1,
        )
        await collector.start()

        trace_id = f"tr-sec-{uuid.uuid4().hex[:8]}"
        span_id = str(uuid.uuid4())

        secret_attributes = {
            "api_key": "sk-or-v1-live-secret-test-token-to-audit",
            "db_url": "postgresql+asyncpg://superuser:P@ssword123@prod-cluster.internal:5432/secrets",
            "authorization": "Bearer eyJhbGciOiJSUzI1NiIsInR5cCI6IkpXVCJ9.sensitive_payload",
            "user_id": "usr_executive_john_doe",
            "query": "select customer financial records",
            "safe_metric": 100,
        }

        span = SpanRecord(
            span_id=span_id,
            trace_id=trace_id,
            request_id="req-sec-audit",
            span_name="sensitive_model_call",
            span_type=SpanType.LLM_INVOCATION,
            attributes=secret_attributes,
        )

        collector.emit_span(span)
        await asyncio.sleep(0.3)
        await collector.stop(timeout_seconds=2.0)

        # Audit PostgreSQL database table directly via raw SQL
        async with db_session_factory() as session:
            result = await session.execute(
                sa.text("SELECT attributes FROM llmops.spans WHERE span_id = :span_id"),
                {"span_id": uuid.UUID(span_id)},
            )
            row = result.scalar_one_or_none()

        assert row is not None
        db_json_str = str(row)

        # Assert no sensitive secrets exist in PostgreSQL
        assert "sk-or-v1-live-secret" not in db_json_str
        assert "P@ssword123" not in db_json_str
        assert "eyJhbGci" not in db_json_str
        assert "usr_executive_john_doe" not in db_json_str
        assert "select customer financial records" not in db_json_str

        # Assert redacted markers and HMAC transformations
        assert row.get("api_key_redacted") == "[REDACTED_SECRET]"
        assert row.get("db_url_redacted") == "[REDACTED_SECRET]"
        assert row.get("authorization_redacted") == "[REDACTED_SECRET]"
        assert "user_id_hmac" in row
        assert "query_hmac" in row
        assert row.get("safe_metric") == 100

    @pytest.mark.asyncio
    async def test_live_high_concurrency_collector_throughput(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Flood collector with 500 spans across 10 concurrent tasks."""
        collector = LLMOpsCollector(
            session_factory=db_session_factory,
            buffer_max_size=2000,
            batch_size=100,
            flush_interval_seconds=0.1,
        )
        await collector.start()

        num_tasks = 10
        spans_per_task = 50
        total_expected = num_tasks * spans_per_task

        async def worker(task_idx: int) -> None:
            for i in range(spans_per_task):
                collector.emit_span(
                    SpanRecord(
                        trace_id=f"tr-conc-{task_idx}",
                        request_id=f"req-conc-{task_idx}-{i}",
                        span_name=f"step_{i}",
                        span_type=SpanType.AGENT_STEP,
                        attributes={"task_idx": task_idx, "iter": i},
                    )
                )

        start_time = time.perf_counter()
        await asyncio.gather(*(worker(t) for t in range(num_tasks)))
        enqueue_duration_ms = (time.perf_counter() - start_time) * 1000.0

        # Wait for drain and stop
        await asyncio.sleep(0.5)
        await collector.stop(timeout_seconds=3.0)

        metrics = collector.get_metrics()
        assert metrics.enqueued_count == total_expected
        assert metrics.persisted_count == total_expected
        assert metrics.dropped_debug_count == 0
        assert metrics.queue_depth == 0

        # Compute enqueue throughput
        throughput = total_expected / (enqueue_duration_ms / 1000.0)
        assert throughput > 1000.0  # Must exceed 1,000 enqueues/sec
