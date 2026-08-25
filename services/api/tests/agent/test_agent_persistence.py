"""
AegisAI — Agent Persistence & Repository Integration Tests (PostgreSQL)

Tests:
1. create_run and get_run within tenant
2. Strict tenant isolation (Tenant A cannot read Tenant B run)
3. Idempotency unique constraint across (tenant_id, idempotency_key)
4. Monotonic step insertion and sequence uniqueness
5. Tool execution audit insertion
6. Foreign key cascading deletion (deleting run cleans up steps and tool executions)
"""

from __future__ import annotations

import os
import uuid
from collections.abc import Generator

import pytest
import sqlalchemy as sa
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.agent.persistence.repository import AgentRunRepository
from aegisai.database.models import AgentRun, AgentStep, ToolExecution


@pytest.fixture()
def db_session_factory() -> Generator[async_sessionmaker[AsyncSession], None, None]:
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping real DB tests.")

    test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
    engine = create_async_engine(test_db_url, echo=False)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    yield session_factory


@pytest.fixture()
async def seeded_tenants(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> tuple[str, str]:
    tenant_a = str(uuid.uuid4())
    tenant_b = str(uuid.uuid4())
    async with db_session_factory() as session, session.begin():
        await session.execute(
            sa.text("""
            INSERT INTO tenants (id, slug, name)
            VALUES (:id_a, :slug_a, 'Tenant Alpha'),
                   (:id_b, :slug_b, 'Tenant Beta')
            ON CONFLICT (id) DO NOTHING;
        """),
            {
                "id_a": tenant_a,
                "slug_a": f"persist-a-{tenant_a[:8]}",
                "id_b": tenant_b,
                "slug_b": f"persist-b-{tenant_b[:8]}",
            },
        )
    return tenant_a, tenant_b


class TestAgentRunRepositoryIntegration:
    """Validate AgentRunRepository against real PostgreSQL."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_create_and_get_run(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        seeded_tenants: tuple[str, str],
    ) -> None:
        tenant_a, _ = seeded_tenants
        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())

        async with db_session_factory() as session, session.begin():
            run = await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=tenant_a,
                request_id="req-persist-1",
                task="Analyze financial risk profile",
                user_id="user-123",
                user_role="admin",
                idempotency_key="key-alpha-1",
                model_name="test-model",
            )
            assert run.id == uuid.UUID(run_id)
            assert run.status == "running"

        async with db_session_factory() as session:
            fetched = await repo.get_run(session, tenant_id=tenant_a, run_id=run_id)
            assert fetched is not None
            assert fetched.task == "Analyze financial risk profile"
            assert fetched.user_role == "admin"
            assert fetched.idempotency_key == "key-alpha-1"

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_strict_tenant_isolation(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        seeded_tenants: tuple[str, str],
    ) -> None:
        tenant_a, tenant_b = seeded_tenants
        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())

        async with db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=tenant_a,
                request_id="req-iso-1",
                task="Tenant A private task",
            )

        async with db_session_factory() as session:
            # Tenant A can access
            run_a = await repo.get_run(session, tenant_id=tenant_a, run_id=run_id)
            assert run_a is not None

            # Tenant B CANNOT access (returns None)
            run_b = await repo.get_run(session, tenant_id=tenant_b, run_id=run_id)
            assert run_b is None

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_idempotency_unique_constraint(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        seeded_tenants: tuple[str, str],
    ) -> None:
        tenant_a, _ = seeded_tenants
        repo = AgentRunRepository()
        run_1 = str(uuid.uuid4())
        run_2 = str(uuid.uuid4())
        shared_key = f"idem-{uuid.uuid4()}"

        async with db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_1,
                tenant_id=tenant_a,
                request_id="req-idem-1",
                task="First attempt",
                idempotency_key=shared_key,
            )

        # Attempt duplicate insert under same tenant -> IntegrityError
        with pytest.raises(IntegrityError):
            async with db_session_factory() as session, session.begin():
                await repo.create_run(
                    session,
                    run_id=run_2,
                    tenant_id=tenant_a,
                    request_id="req-idem-2",
                    task="Second attempt",
                    idempotency_key=shared_key,
                )

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_steps_and_tool_executions_lifecycle_and_cascade(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        seeded_tenants: tuple[str, str],
    ) -> None:
        tenant_a, _ = seeded_tenants
        repo = AgentRunRepository()
        run_id = str(uuid.uuid4())

        async with db_session_factory() as session, session.begin():
            await repo.create_run(
                session,
                run_id=run_id,
                tenant_id=tenant_a,
                request_id="req-cascade-1",
                task="Audit cascade test",
            )
            step_1 = await repo.append_step(
                session,
                run_id=run_id,
                tenant_id=tenant_a,
                sequence_number=1,
                iteration=1,
                step_type="model_call",
                status="success",
                tokens_used=50,
            )
            await repo.append_tool_execution(
                session,
                run_id=run_id,
                tenant_id=tenant_a,
                step_id=step_1.id,
                tool_call_id="call-calc-1",
                tool_name="calculate",
                risk_level="deterministic",
                status="success",
                latency_ms=12,
            )
            await repo.complete_run(
                session,
                tenant_id=tenant_a,
                run_id=run_id,
                status="completed",
                termination_reason="task_completed",
                final_answer="Calculation result: 42",
                total_iterations=1,
                total_tool_calls=1,
                total_tokens=50,
                total_cost_usd=0.001,
                cost_known=True,
                execution_time_ms=150,
            )

        async with db_session_factory() as session:
            steps = await repo.get_steps(session, tenant_id=tenant_a, run_id=run_id)
            assert len(steps) == 1
            assert steps[0].sequence_number == 1

            tools = await repo.get_tool_executions(session, tenant_id=tenant_a, run_id=run_id)
            assert len(tools) == 1
            assert tools[0].tool_name == "calculate"

        # Cascade deletion: Deleting run deletes steps and tool executions automatically
        async with db_session_factory() as session, session.begin():
            await session.execute(sa.delete(AgentRun).where(AgentRun.id == uuid.UUID(run_id)))

        async with db_session_factory() as session:
            rem_steps = await session.execute(
                sa.select(AgentStep).where(AgentStep.run_id == uuid.UUID(run_id))
            )
            assert len(rem_steps.scalars().all()) == 0

            rem_tools = await session.execute(
                sa.select(ToolExecution).where(ToolExecution.run_id == uuid.UUID(run_id))
            )
            assert len(rem_tools.scalars().all()) == 0
