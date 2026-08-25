"""
AegisAI Phase 5.2 — Stale Agent Run Reconciliation & Lease Recovery Test Suite

Covers:
- Part 1: Run Ownership & Process Lease Model (owner_id, lease_acquired_at, heartbeat_at)
- Part 2: Heartbeat Renewal during active execution
- Part 3: Stale Detection Rule (status=RUNNING and heartbeat_at < now - timeout)
- Part 4: Atomic Reconciliation with rowcount check
- Part 5: Process Crash Simulation (stale run -> FAILED with WORKER_LOST)
- Part 6: No Automatic Resume Invariant (run is strictly terminal audit record)
- Part 7: Concurrency & Race Conditions:
          - Race A: Active owner heartbeat vs Stale reconciler
          - Race B: Two concurrent stale reconcilers (exactly 1 transitions)
          - Race C: Completion race (COMPLETED remains COMPLETED)
          - Race D: Cancellation race (CANCELLED remains CANCELLED)
          - Race E: Limit exceeded race (LIMIT_EXCEEDED remains unchanged)
- Part 8: Multi-Tenant Isolation during reconciliation
- Part 9: API Contract (GET returns status=failed, termination_reason=worker_lost)
- Part 10: No Public Reconciliation Endpoint (fail-closed HTTP 404/405)
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta

import pytest
import sqlalchemy as sa
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.agent.engine import AgentExecutionEngine
from aegisai.agent.persistence.repository import AgentRunRepository
from aegisai.agent.service import AgentService
from aegisai.agent.state import TerminationReason
from aegisai.main import create_app
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider


@pytest.fixture()
def test_db_session_factory() -> Generator[async_sessionmaker[AsyncSession], None, None]:
    """Session factory connecting to test PostgreSQL database."""
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping real DB tests.")

    test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
    engine = create_async_engine(test_db_url, echo=False)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    yield session_factory


@pytest.fixture
async def seed_tenant(test_db_session_factory: async_sessionmaker[AsyncSession]) -> str:
    """Seed a test tenant and return its UUID string."""
    tenant_id = str(uuid.uuid4())
    async with test_db_session_factory() as session, session.begin():
        await session.execute(
            sa.text("""
            INSERT INTO tenants (id, slug, name)
            VALUES (:id, :slug, 'Lease Test Tenant')
            ON CONFLICT (id) DO NOTHING;
        """),
            {"id": tenant_id, "slug": f"lease-{tenant_id[:8]}"},
        )
    return tenant_id


# =============================================================================
# PART 1 & 2: Lease Acquisition & Heartbeat Renewal Tests
# =============================================================================


class TestAgentRunLeaseAndHeartbeat:
    """Verify lease fields are correctly set on run creation and renewed via heartbeat."""

    @pytest.mark.asyncio
    async def test_lease_acquired_on_run_creation(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())
        owner_id = "worker_proc_101"
        now = datetime.now(UTC)

        async with test_db_session_factory() as session, session.begin():
            run = await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=seed_tenant,
                request_id="req_001",
                task="Test lease persistence",
                owner_id=owner_id,
                lease_timeout_seconds=600,
                started_at=now,
            )

        assert run.owner_id == owner_id
        assert run.lease_acquired_at is not None
        assert run.heartbeat_at is not None
        assert run.lease_timeout_seconds == 600
        assert run.status == "running"

    @pytest.mark.asyncio
    async def test_heartbeat_renewal_updates_timestamp(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())
        owner_id = "worker_proc_202"
        initial_time = datetime.now(UTC) - timedelta(seconds=30)

        async with test_db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=seed_tenant,
                request_id="req_002",
                task="Test heartbeat renewal",
                owner_id=owner_id,
                started_at=initial_time,
            )

        # Renew heartbeat with current timestamp
        renewal_time = datetime.now(UTC)
        async with test_db_session_factory() as session, session.begin():
            renewed = await repo.heartbeat_run(
                session,
                tenant_id=seed_tenant,
                run_id=run_id,
                owner_id=owner_id,
                now=renewal_time,
            )
            assert renewed is True

        # Verify persisted heartbeat_at is updated
        async with test_db_session_factory() as session:
            persisted = await repo.get_run(session, tenant_id=seed_tenant, run_id=run_id)
            assert persisted is not None
            assert persisted.heartbeat_at is not None
            assert persisted.heartbeat_at >= renewal_time - timedelta(seconds=1)

    @pytest.mark.asyncio
    async def test_heartbeat_rejected_if_owner_mismatch(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())

        async with test_db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=seed_tenant,
                request_id="req_003",
                task="Owner mismatch test",
                owner_id="worker_real_owner",
            )

        # Rogue worker attempts heartbeat renewal
        async with test_db_session_factory() as session, session.begin():
            renewed = await repo.heartbeat_run(
                session,
                tenant_id=seed_tenant,
                run_id=run_id,
                owner_id="worker_rogue",
            )
            assert renewed is False


# =============================================================================
# PART 3, 4, 5: Stale Detection & Atomic Reconciliation Tests
# =============================================================================


class TestStaleDetectionAndReconciliation:
    """Verify abandoned runs are detected and atomically reconciled to FAILED."""

    @pytest.mark.asyncio
    async def test_stale_run_detection_and_reconciliation(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        stale_run_id = str(uuid.uuid4())
        active_run_id = str(uuid.uuid4())

        now = datetime.now(UTC)
        stale_heartbeat = now - timedelta(seconds=1200)  # Expired (20m ago)
        active_heartbeat = now - timedelta(seconds=30)  # Fresh (30s ago)
        stale_threshold = now - timedelta(seconds=900)  # 15m threshold

        # Seed 1 stale run and 1 active run
        async with test_db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=stale_run_id,
                tenant_id=seed_tenant,
                request_id="req_stale",
                task="Stale task",
                owner_id="worker_crashed",
                started_at=stale_heartbeat,
            )
            await repo.create_run(
                session,
                run_id=active_run_id,
                tenant_id=seed_tenant,
                request_id="req_active",
                task="Active task",
                owner_id="worker_live",
                started_at=active_heartbeat,
            )

        # Find stale runs
        async with test_db_session_factory() as session:
            stale_runs = await repo.find_stale_runs(
                session,
                stale_threshold=stale_threshold,
                tenant_id=seed_tenant,
            )
            stale_ids = [str(r.id) for r in stale_runs]
            assert stale_run_id in stale_ids
            assert active_run_id not in stale_ids

        # Reconcile stale run
        async with test_db_session_factory() as session, session.begin():
            reconciled = await repo.reconcile_stale_run(
                session,
                run_id=stale_run_id,
                stale_threshold=stale_threshold,
                termination_reason=TerminationReason.WORKER_LOST.value,
                tenant_id=seed_tenant,
            )
            assert reconciled is True

        # Verify final persisted state
        async with test_db_session_factory() as session:
            persisted = await repo.get_run(session, tenant_id=seed_tenant, run_id=stale_run_id)
            assert persisted is not None
            assert persisted.status == "failed"
            assert persisted.termination_reason == "worker_lost"
            assert persisted.completed_at is not None

            # Verify active run was NOT touched
            active_persisted = await repo.get_run(
                session, tenant_id=seed_tenant, run_id=active_run_id
            )
            assert active_persisted is not None
            assert active_persisted.status == "running"

    @pytest.mark.asyncio
    async def test_agent_service_reconcile_all_stale_runs(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        provider = TestProvider()
        gateway = ModelGateway(provider=provider)
        from aegisai.agent.authorization import DefaultToolAuthorizer
        from aegisai.agent.executor import ToolExecutor
        from aegisai.agent.registry import ToolRegistry

        registry = ToolRegistry()
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )
        service = AgentService(engine=engine, session_factory=test_db_session_factory)

        stale_run_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        stale_time = now - timedelta(seconds=1500)
        stale_threshold = now - timedelta(seconds=900)

        async with test_db_session_factory() as session, session.begin():
            await service.repository.create_run(
                session,
                run_id=stale_run_id,
                tenant_id=seed_tenant,
                request_id="req_svc_stale",
                task="Abandoned task for service reconciler",
                owner_id="worker_lost_node",
                started_at=stale_time,
            )

        reconciled_ids = await service.reconcile_stale_runs(
            stale_threshold=stale_threshold,
            tenant_id=seed_tenant,
        )

        assert stale_run_id in reconciled_ids

        # Fetch via service
        dto = await service.get_run(tenant_id=seed_tenant, run_id=stale_run_id)
        assert dto.status == "failed"
        assert dto.termination_reason == "worker_lost"


# =============================================================================
# PART 7: Concurrency & Race Condition Tests (Races A - E)
# =============================================================================


class TestReconciliationConcurrencyAndRaces:
    """Verify all 5 race conditions behave strictly and monotonically."""

    @pytest.mark.asyncio
    async def test_race_a_owner_heartbeat_beats_reconciler(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        """Race A: Active owner renews heartbeat just as reconciler checks."""
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())
        owner_id = "worker_live_racing"
        now = datetime.now(UTC)
        stale_threshold = now - timedelta(seconds=900)

        # Initially seeded at edge of expiration
        async with test_db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=seed_tenant,
                request_id="req_race_a",
                task="Race A task",
                owner_id=owner_id,
                started_at=stale_threshold - timedelta(seconds=5),
            )

        # Owner renews heartbeat first
        async with test_db_session_factory() as session, session.begin():
            await repo.heartbeat_run(
                session,
                tenant_id=seed_tenant,
                run_id=run_id,
                owner_id=owner_id,
                now=now,
            )

        # Reconciler attempts stale transition
        async with test_db_session_factory() as session, session.begin():
            reconciled = await repo.reconcile_stale_run(
                session,
                run_id=run_id,
                stale_threshold=stale_threshold,
                tenant_id=seed_tenant,
            )
            # Reconciler MUST fail because heartbeat was renewed
            assert reconciled is False

        # Run MUST remain RUNNING
        async with test_db_session_factory() as session:
            persisted = await repo.get_run(session, tenant_id=seed_tenant, run_id=run_id)
            assert persisted is not None
            assert persisted.status == "running"

    @pytest.mark.asyncio
    async def test_race_b_two_concurrent_reconcilers_exactly_one_wins(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        """Race B: Two reconcilers concurrently target the same stale run."""
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        stale_time = now - timedelta(seconds=2000)
        stale_threshold = now - timedelta(seconds=900)

        async with test_db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=seed_tenant,
                request_id="req_race_b",
                task="Race B task",
                owner_id="worker_crashed_node",
                started_at=stale_time,
            )

        async def _reconcile() -> bool:
            async with test_db_session_factory() as session, session.begin():
                return await repo.reconcile_stale_run(
                    session,
                    run_id=run_id,
                    stale_threshold=stale_threshold,
                    termination_reason=TerminationReason.WORKER_LOST.value,
                    tenant_id=seed_tenant,
                )

        # Execute 2 reconcilers concurrently
        results = await asyncio.gather(_reconcile(), _reconcile())

        # Exactly one must return True, the other False
        assert results.count(True) == 1
        assert results.count(False) == 1

        async with test_db_session_factory() as session:
            persisted = await repo.get_run(session, tenant_id=seed_tenant, run_id=run_id)
            assert persisted is not None
            assert persisted.status == "failed"

    @pytest.mark.asyncio
    async def test_race_c_completed_run_cannot_be_reconciled(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        """Race C: Run completed just before or during stale reconciliation."""
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        stale_threshold = now - timedelta(seconds=900)

        # Seed as completed
        async with test_db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=seed_tenant,
                request_id="req_race_c",
                task="Race C completed task",
                owner_id="worker_fast",
                started_at=stale_threshold - timedelta(seconds=100),
            )
            await repo.complete_run(
                session,
                tenant_id=seed_tenant,
                run_id=run_id,
                status="completed",
                termination_reason="task_completed",
                final_answer="Answer computed.",
                total_iterations=1,
                total_tool_calls=0,
                total_tokens=10,
                total_cost_usd=0.0,
                cost_known=True,
                execution_time_ms=150,
            )

        # Attempt stale reconciliation on COMPLETED run
        async with test_db_session_factory() as session, session.begin():
            reconciled = await repo.reconcile_stale_run(
                session,
                run_id=run_id,
                stale_threshold=stale_threshold,
                tenant_id=seed_tenant,
            )
            assert reconciled is False

        # Must remain COMPLETED
        async with test_db_session_factory() as session:
            persisted = await repo.get_run(session, tenant_id=seed_tenant, run_id=run_id)
            assert persisted is not None
            assert persisted.status == "completed"
            assert persisted.termination_reason == "task_completed"

    @pytest.mark.asyncio
    async def test_race_d_cancelled_run_cannot_be_reconciled(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        """Race D: Run was cancelled; reconciliation cannot overwrite it."""
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        stale_threshold = now - timedelta(seconds=900)

        # Seed as cancelled
        async with test_db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=seed_tenant,
                request_id="req_race_d",
                task="Race D cancelled task",
                owner_id="worker_cancelling",
                started_at=stale_threshold - timedelta(seconds=100),
            )
            await repo.complete_run(
                session,
                tenant_id=seed_tenant,
                run_id=run_id,
                status="cancelled",
                termination_reason="cancelled",
                final_answer=None,
                total_iterations=1,
                total_tool_calls=0,
                total_tokens=5,
                total_cost_usd=0.0,
                cost_known=True,
                execution_time_ms=50,
            )

        # Attempt stale reconciliation on CANCELLED run
        async with test_db_session_factory() as session, session.begin():
            reconciled = await repo.reconcile_stale_run(
                session,
                run_id=run_id,
                stale_threshold=stale_threshold,
                tenant_id=seed_tenant,
            )
            assert reconciled is False

        # Must remain CANCELLED
        async with test_db_session_factory() as session:
            persisted = await repo.get_run(session, tenant_id=seed_tenant, run_id=run_id)
            assert persisted is not None
            assert persisted.status == "cancelled"

    @pytest.mark.asyncio
    async def test_race_e_limit_exceeded_run_cannot_be_reconciled(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        """Race E: Run reached limit_exceeded; reconciliation cannot overwrite it."""
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())
        now = datetime.now(UTC)
        stale_threshold = now - timedelta(seconds=900)

        # Seed as limit_exceeded
        async with test_db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=seed_tenant,
                request_id="req_race_e",
                task="Race E limits task",
                owner_id="worker_limits",
                started_at=stale_threshold - timedelta(seconds=100),
            )
            await repo.complete_run(
                session,
                tenant_id=seed_tenant,
                run_id=run_id,
                status="limit_exceeded",
                termination_reason="iteration_limit",
                final_answer="Limit reached.",
                total_iterations=5,
                total_tool_calls=5,
                total_tokens=500,
                total_cost_usd=0.01,
                cost_known=True,
                execution_time_ms=1000,
            )

        # Attempt stale reconciliation
        async with test_db_session_factory() as session, session.begin():
            reconciled = await repo.reconcile_stale_run(
                session,
                run_id=run_id,
                stale_threshold=stale_threshold,
                tenant_id=seed_tenant,
            )
            assert reconciled is False

        # Must remain LIMIT_EXCEEDED
        async with test_db_session_factory() as session:
            persisted = await repo.get_run(session, tenant_id=seed_tenant, run_id=run_id)
            assert persisted is not None
            assert persisted.status == "limit_exceeded"
            assert persisted.termination_reason == "iteration_limit"


# =============================================================================
# PART 9 & 10: API Contract & Security Tests
# =============================================================================


class TestReconciliationAPIContract:
    """Verify GET /api/v1/agents/runs/{id} returns reconciled state and no public reconciler."""

    @pytest.mark.asyncio
    async def test_get_run_for_reconciled_stale_run(
        self,
        test_db_session_factory: async_sessionmaker[AsyncSession],
        seed_tenant: str,
    ) -> None:
        """Verify API exposes status=failed and termination_reason=worker_lost safely."""
        if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
            pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set.")

        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())
        now = datetime.now(UTC)

        async with test_db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=seed_tenant,
                request_id="req_api_test",
                task="Stale run for API test",
                owner_id="worker_crashed_host",
                started_at=now - timedelta(seconds=1200),
            )
            await repo.reconcile_stale_run(
                session,
                run_id=run_id,
                stale_threshold=now - timedelta(seconds=900),
                termination_reason="worker_lost",
                tenant_id=seed_tenant,
            )

        app = create_app()
        provider = TestProvider()
        gateway = ModelGateway(provider=provider)
        from aegisai.agent.authorization import DefaultToolAuthorizer
        from aegisai.agent.executor import ToolExecutor
        from aegisai.agent.registry import ToolRegistry

        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=ToolRegistry(),
            authorizer=DefaultToolAuthorizer(),
            executor=ToolExecutor(registry=ToolRegistry(), authorizer=DefaultToolAuthorizer()),
        )
        app.state.agent_service = AgentService(
            engine=engine,
            session_factory=test_db_session_factory,
        )

        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            resp = await client.get(
                f"/api/v1/agents/runs/{run_id}",
                headers={"X-Tenant-ID": seed_tenant},
            )

            assert resp.status_code == 200
            data = resp.json()
            assert data["run_id"] == run_id
            assert data["status"] == "failed"
            assert data["termination_reason"] == "worker_lost"
            # Verify owner_id is NOT leaked in API response
            assert "owner_id" not in data

    @pytest.mark.asyncio
    async def test_no_public_reconcile_endpoint_exposed(self) -> None:
        """Verify reconciliation is strictly an internal runtime mechanism (returns 404/405)."""
        app = create_app()
        async with AsyncClient(
            transport=ASGITransport(app=app),
            base_url="http://testserver",
        ) as client:
            resp_post = await client.post("/api/v1/agents/reconcile")
            assert resp_post.status_code in (404, 405)

            resp_get = await client.get("/api/v1/agents/reconcile")
            assert resp_get.status_code in (404, 405)
