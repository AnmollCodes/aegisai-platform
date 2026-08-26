"""
AegisAI — LLMOps Phase 7.6 Alerting PostgreSQL Integration Tests

Tests against real PostgreSQL:
- Atomic deduplication: (rule, provider, model, scope, window) -> 1 alert instance
- Concurrent race test: 10 concurrent workers evaluating same alert -> 1 canonical row
- Cooldown period semantics and occurrence increments
- Lifecycle state transitions (OPEN -> ACKNOWLEDGED -> RESOLVED) with audit trails
- Cross-tenant isolation enforcement
- SLO definition and evaluation snapshot persistence
- Database secret safety audit
"""

from __future__ import annotations

import asyncio
import os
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

from aegisai.database.models import (
    Base,
    LLMOpsAlertModel,
    LLMOpsAlertRuleModel,
    LLMOpsSLOHistoryModel,
    Tenant,
)
from aegisai.errors import BadRequestError, NotFoundError
from aegisai.llmops.alerting.contracts import (
    AlertCondition,
    AlertRecord,
    AlertRuleRecord,
    AlertSeverity,
    AlertStatus,
    AlertType,
    SLODefinitionRecord,
    SLODirection,
    SLOEvaluationRecord,
    SLOStatus,
)
from aegisai.llmops.alerting.repository import LLMOpsAlertRepository, compute_dedup_key
from aegisai.llmops.registry.contracts import ScopeType

RUN_INTEGRATION = os.getenv("AEGIS_INTEGRATION_TESTS", "0") == "1"
pytestmark = pytest.mark.skipif(
    not RUN_INTEGRATION,
    reason="PostgreSQL integration tests disabled (AEGIS_INTEGRATION_TESTS != 1)",
)


@pytest_asyncio.fixture
async def db_session_factory() -> async_sessionmaker[AsyncSession]:
    """Ensure schema exists and provide async sessionmaker."""
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping live DB tests.")

    test_db_url = os.environ.get(
        "DATABASE_URL", "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
    )
    engine = create_async_engine(test_db_url, echo=False)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)

    async with engine.begin() as conn:
        await conn.execute(sa.text("CREATE SCHEMA IF NOT EXISTS llmops;"))
        await conn.run_sync(Base.metadata.create_all)

    yield session_factory
    await engine.dispose()


class TestLLMOpsAlertingPostgresIntegration:
    """Integration test suite for alert persistence, deduplication, concurrency, and security."""

    @pytest.mark.asyncio
    async def test_alert_rule_and_atomic_deduplication(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify that identical alert signals update the single canonical record."""
        repo = LLMOpsAlertRepository()
        rule_id = str(uuid.uuid4())
        window_id = f"w_{uuid.uuid4().hex[:8]}"

        rule = AlertRuleRecord(
            rule_id=rule_id,
            name="Test Outage Rule",
            alert_type=AlertType.PROVIDER_OUTAGE,
            severity=AlertSeverity.CRITICAL,
            metric="failure_rate",
            condition=AlertCondition.GT,
            threshold=0.5,
            cooldown_seconds=3600,
        )

        async with db_session_factory() as session, session.begin():
            await repo.upsert_alert_rule(session, rule)

        # 1. First trigger
        now = datetime.now(UTC)
        dedup_key = compute_dedup_key(rule_id, "GLOBAL", window_id, "openrouter", "gpt-4o", None)
        alert_1 = AlertRecord(
            alert_id=str(uuid.uuid4()),
            rule_id=rule_id,
            dedup_key=dedup_key,
            alert_type=AlertType.PROVIDER_OUTAGE,
            severity=AlertSeverity.CRITICAL,
            scope=ScopeType.GLOBAL,
            provider="openrouter",
            model="gpt-4o",
            window_id=window_id,
            current_value=0.75,
            threshold=0.5,
            first_seen=now,
            last_seen=now,
            occurrence_count=1,
            cooldown_until=now + timedelta(seconds=3600),
        )

        async with db_session_factory() as session, session.begin():
            saved_1 = await repo.upsert_alert(session, alert_1)
            assert saved_1.occurrence_count == 1
            assert saved_1.status == AlertStatus.OPEN

        # 2. Second trigger in same window with new alert_id -> Must update same record
        alert_2 = AlertRecord(
            alert_id=str(uuid.uuid4()),  # Different transient ID
            rule_id=rule_id,
            dedup_key=dedup_key,  # Same deterministic key!
            alert_type=AlertType.PROVIDER_OUTAGE,
            severity=AlertSeverity.CRITICAL,
            scope=ScopeType.GLOBAL,
            provider="openrouter",
            model="gpt-4o",
            window_id=window_id,
            current_value=0.85,
            threshold=0.5,
            first_seen=now,
            last_seen=now + timedelta(minutes=5),
            occurrence_count=1,
            cooldown_until=now + timedelta(seconds=3600),
        )

        async with db_session_factory() as session, session.begin():
            saved_2 = await repo.upsert_alert(session, alert_2)
            assert saved_2.alert_id == saved_1.alert_id  # Canonical ID preserved!
            assert saved_2.occurrence_count == 2
            assert saved_2.current_value == 0.85

        # Verify only 1 row exists in PostgreSQL
        async with db_session_factory() as session:
            count = await session.scalar(
                sa.select(sa.func.count(LLMOpsAlertModel.id)).where(
                    LLMOpsAlertModel.dedup_key == dedup_key
                )
            )
            assert count == 1

    @pytest.mark.asyncio
    async def test_concurrent_alert_evaluation_race_proof(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify 10 concurrent workers triggering same alert window produce 1 row."""
        repo = LLMOpsAlertRepository()
        rule_id = str(uuid.uuid4())
        window_id = f"race_win_{uuid.uuid4().hex[:8]}"

        rule = AlertRuleRecord(
            rule_id=rule_id,
            name="Race Condition Test Rule",
            alert_type=AlertType.RATE_LIMIT_SPIKE,
            severity=AlertSeverity.HIGH,
            metric="rate_limit_count",
            condition=AlertCondition.GT,
            threshold=10.0,
        )

        async with db_session_factory() as session, session.begin():
            await repo.upsert_alert_rule(session, rule)

        dedup_key = compute_dedup_key(rule_id, "GLOBAL", window_id, "bedrock", "claude-3-5", None)
        now = datetime.now(UTC)

        async def worker_task() -> AlertRecord:
            async with db_session_factory() as session, session.begin():
                alert = AlertRecord(
                    alert_id=str(uuid.uuid4()),
                    rule_id=rule_id,
                    dedup_key=dedup_key,
                    alert_type=AlertType.RATE_LIMIT_SPIKE,
                    severity=AlertSeverity.HIGH,
                    scope=ScopeType.GLOBAL,
                    provider="bedrock",
                    model="claude-3-5",
                    window_id=window_id,
                    current_value=15.0,
                    threshold=10.0,
                    first_seen=now,
                    last_seen=now,
                    occurrence_count=1,
                    cooldown_until=now + timedelta(seconds=3600),
                )
                return await repo.upsert_alert(session, alert)

        # Launch 10 concurrent workers simultaneously
        results = await asyncio.gather(*(worker_task() for _ in range(10)))

        # All workers must resolve to the identical canonical alert_id
        canonical_ids = {r.alert_id for r in results}
        assert len(canonical_ids) == 1

        # Verify DB row count is exactly 1 and occurrence_count is 10
        async with db_session_factory() as session:
            db_alert = (
                await session.execute(
                    sa.select(LLMOpsAlertModel).where(LLMOpsAlertModel.dedup_key == dedup_key)
                )
            ).scalar_one()
            assert db_alert.occurrence_count == 10

    @pytest.mark.asyncio
    async def test_alert_lifecycle_state_transitions_and_audit(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify lifecycle state machine: OPEN -> ACKNOWLEDGED -> RESOLVED."""
        repo = LLMOpsAlertRepository()
        rule_id = str(uuid.uuid4())
        window_id = f"w_{uuid.uuid4().hex[:8]}"

        rule = AlertRuleRecord(
            rule_id=rule_id,
            name="Lifecycle Test Rule",
            alert_type=AlertType.SERVER_ERROR_SPIKE,
            severity=AlertSeverity.HIGH,
            metric="server_error_count",
            condition=AlertCondition.GT,
            threshold=5.0,
        )

        async with db_session_factory() as session, session.begin():
            await repo.upsert_alert_rule(session, rule)

        dedup_key = compute_dedup_key(rule_id, "GLOBAL", window_id)
        now = datetime.now(UTC)

        # 1. Create OPEN alert
        async with db_session_factory() as session, session.begin():
            alert = await repo.upsert_alert(
                session,
                AlertRecord(
                    alert_id=str(uuid.uuid4()),
                    rule_id=rule_id,
                    dedup_key=dedup_key,
                    alert_type=AlertType.SERVER_ERROR_SPIKE,
                    severity=AlertSeverity.HIGH,
                    scope=ScopeType.GLOBAL,
                    window_id=window_id,
                    current_value=8.0,
                    threshold=5.0,
                    first_seen=now,
                    last_seen=now,
                    cooldown_until=now + timedelta(seconds=3600),
                ),
            )
            assert alert.status == AlertStatus.OPEN

        alert_id = alert.alert_id

        # 2. Acknowledge alert
        async with db_session_factory() as session, session.begin():
            ack = await repo.transition_alert_status(
                session=session,
                alert_id=alert_id,
                target_status=AlertStatus.ACKNOWLEDGED,
                user_id="operator-123",
            )
            assert ack.status == AlertStatus.ACKNOWLEDGED
            assert ack.acknowledged_by == "operator-123"
            assert ack.acknowledged_at is not None

        # 3. Resolve alert
        async with db_session_factory() as session, session.begin():
            resolved = await repo.transition_alert_status(
                session=session,
                alert_id=alert_id,
                target_status=AlertStatus.RESOLVED,
                user_id="engineer-456",
            )
            assert resolved.status == AlertStatus.RESOLVED
            assert resolved.resolved_by == "engineer-456"
            assert resolved.resolved_at is not None

        # 4. Attempt illegal transition from RESOLVED back to OPEN -> Must raise BadRequestError
        async with db_session_factory() as session, session.begin():
            with pytest.raises(BadRequestError) as exc_info:
                await repo.transition_alert_status(
                    session=session,
                    alert_id=alert_id,
                    target_status=AlertStatus.OPEN,
                    user_id="attacker",
                )
            assert "Cannot transition alert" in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_tenant_isolation_in_alerting(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify strict isolation: Tenant A cannot access Tenant B alerts."""
        repo = LLMOpsAlertRepository()
        t_a = str(uuid.uuid4())
        t_b = str(uuid.uuid4())

        async with db_session_factory() as session, session.begin():
            session.add(
                Tenant(id=uuid.UUID(t_a), name="Tenant A", slug=f"a-{uuid.uuid4().hex[:4]}")
            )
            session.add(
                Tenant(id=uuid.UUID(t_b), name="Tenant B", slug=f"b-{uuid.uuid4().hex[:4]}")
            )

            rule_b = AlertRuleRecord(
                rule_id=str(uuid.uuid4()),
                name="Tenant B Private Rule",
                alert_type=AlertType.COST_ANOMALY,
                severity=AlertSeverity.WARNING,
                scope=ScopeType.TENANT,
                tenant_id=t_b,
                metric="known_cost_usd",
                condition=AlertCondition.GT,
                threshold=100.0,
            )
            await repo.upsert_alert_rule(session, rule_b)

            now = datetime.now(UTC)
            alert_b = await repo.upsert_alert(
                session,
                AlertRecord(
                    alert_id=str(uuid.uuid4()),
                    rule_id=rule_b.rule_id,
                    dedup_key=compute_dedup_key(rule_b.rule_id, "TENANT", "win_b", tenant_id=t_b),
                    alert_type=AlertType.COST_ANOMALY,
                    severity=AlertSeverity.WARNING,
                    scope=ScopeType.TENANT,
                    tenant_id=t_b,
                    window_id="win_b",
                    current_value=150.0,
                    threshold=100.0,
                    first_seen=now,
                    last_seen=now,
                    cooldown_until=now + timedelta(seconds=3600),
                ),
            )

        alert_b_id = alert_b.alert_id

        # 1. Tenant A trying to get Tenant B alert -> None
        async with db_session_factory() as session:
            res = await repo.get_alert(session, alert_b_id, tenant_id=t_a)
            assert res is None

        # 2. Tenant A trying to acknowledge Tenant B alert -> NotFoundError
        async with db_session_factory() as session, session.begin():
            with pytest.raises(NotFoundError):
                await repo.transition_alert_status(
                    session=session,
                    alert_id=alert_b_id,
                    target_status=AlertStatus.ACKNOWLEDGED,
                    user_id="user_a",
                    tenant_id=t_a,
                )

        # 3. Tenant A listing alerts -> Does NOT see Tenant B alerts
        async with db_session_factory() as session:
            alerts_a = await repo.list_alerts(session, tenant_id=t_a)
            assert all(a.tenant_id == t_a for a in alerts_a)
            assert alert_b_id not in [a.alert_id for a in alerts_a]

    @pytest.mark.asyncio
    async def test_slo_definition_and_evaluation_persistence(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify persistence of SLO definitions and historical evaluation snapshots."""
        repo = LLMOpsAlertRepository()
        slo_id = str(uuid.uuid4())

        slo = SLODefinitionRecord(
            slo_id=slo_id,
            name="p95 Stage Latency SLO",
            description="Track 95th percentile latency across all models",
            metric="latency_p95_ms",
            target=450.0,
            window="1h",
            measurement_direction=SLODirection.LOWER_IS_BETTER,
            minimum_sample_count=30,
        )

        async with db_session_factory() as session, session.begin():
            await repo.upsert_slo_definition(session, slo)

        now = datetime.now(UTC)
        st = now - timedelta(hours=1)
        et = now

        eval_rec = SLOEvaluationRecord(
            id=str(uuid.uuid4()),
            slo_id=slo_id,
            window_start=st,
            window_end=et,
            observed_value=400.0,
            target_value=450.0,
            sample_count=85,
            status=SLOStatus.HEALTHY,
            allowed_error=450.0,
            consumed_error_budget=400.0 / 450.0,
            remaining_error_budget=1.0 - (400.0 / 450.0),
            is_valid_sample=True,
        )

        # Insert evaluation snapshot
        async with db_session_factory() as session, session.begin():
            saved = await repo.record_slo_evaluation(session, eval_rec)
            assert saved.status == SLOStatus.HEALTHY
            assert saved.is_valid_sample is True

        # Verify in PostgreSQL
        async with db_session_factory() as session:
            db_eval = (
                await session.execute(
                    sa.select(LLMOpsSLOHistoryModel).where(
                        LLMOpsSLOHistoryModel.slo_id == uuid.UUID(slo_id)
                    )
                )
            ).scalar_one()
            assert db_eval.status == "HEALTHY"
            assert db_eval.sample_count == 85

    @pytest.mark.asyncio
    async def test_secret_and_credential_audit_in_alert_database(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
    ) -> None:
        """Verify that no secrets exist in alert tables."""
        forbidden_patterns = ["Bearer ", "eyJ", "sk-ant-", "sk-or-", "password", "SECRET_KEY"]

        async with db_session_factory() as session:
            # Query all alert rows
            alert_rows = (await session.execute(sa.select(LLMOpsAlertModel))).scalars().all()
            for a in alert_rows:
                dump = f"{a.dedup_key} {a.details_json} {a.acknowledged_by} {a.resolved_by}"
                for pattern in forbidden_patterns:
                    assert pattern not in dump, (
                        f"Secret pattern '{pattern}' found in alert row {a.id}"
                    )

            # Query all alert rules
            rule_rows = (await session.execute(sa.select(LLMOpsAlertRuleModel))).scalars().all()
            for r in rule_rows:
                dump = f"{r.name} {r.description} {r.metric}"
                for pattern in forbidden_patterns:
                    assert pattern not in dump, (
                        f"Secret pattern '{pattern}' found in rule row {r.id}"
                    )
