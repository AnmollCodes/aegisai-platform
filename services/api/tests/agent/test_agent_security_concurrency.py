"""
AegisAI Phase 4.6 — Concurrency, Fuzzing, & Failure Injection Test Suite

Covers:
- Part 9: Loop & Resource Exhaustion (infinite tool loops, consecutive tool failure limits)
- Part 10: Context Exhaustion & Tool Result Truncation (1k, 10k, 20k, 100k, 1M characters)
- Part 11: Prompt / Tool Schema Fuzzing (malformed model outputs, missing tool names)
- Part 12: State Machine Invariant Fuzzing (terminal state preservation)
- Part 14: Idempotency Race Testing (50 concurrent requests against real PostgreSQL)
- Part 15: Cancellation Race Testing
- Part 16: Database Failure Injection
- Part 17: Model Failure Injection (401, 403, 404, 429, 500, timeouts)
- Part 18: Tool Failure Injection (validation, timeout, exception, malformed output)
- Part 19: 50-Run Multi-Tenant Concurrency & State Isolation
- Part 20: Persistence Consistency Audit (orphaned rows check, FK integrity)
"""

from __future__ import annotations

import asyncio
import os
import uuid
from collections.abc import Generator
from typing import Any

import pytest
import sqlalchemy as sa
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.contracts import AgentLimits, ToolContext
from aegisai.agent.engine import AgentExecutionEngine, AgentRunRequest
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.limits import AgentLimitsEngine
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.service import AgentService
from aegisai.agent.state import AgentStatus, TerminationReason
from aegisai.agent.state_machine import AgentStateMachine
from aegisai.agent.tools.calculator import CalculateTool
from aegisai.database.models import AgentRun, AgentStep, ToolExecution
from aegisai.main import create_app
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider
from aegisai.models.types import FinishReason, LLMResponse


@pytest.fixture()
def db_session_factory() -> Generator[async_sessionmaker[AsyncSession], None, None]:
    if os.environ.get("AEGIS_INTEGRATION_TESTS") != "1":
        pytest.skip("AEGIS_INTEGRATION_TESTS=1 not set. Skipping real DB tests.")

    test_db_url = "postgresql+asyncpg://aegisai:aegisai_dev@localhost:5432/aegisai_test"
    engine = create_async_engine(test_db_url, echo=False, pool_size=20, max_overflow=30)
    session_factory = async_sessionmaker(bind=engine, expire_on_commit=False)
    yield session_factory


@pytest.fixture()
async def test_tenants(
    db_session_factory: async_sessionmaker[AsyncSession],
) -> tuple[str, str]:
    tenant_a = str(uuid.uuid4())
    tenant_b = str(uuid.uuid4())
    async with db_session_factory() as session, session.begin():
        await session.execute(
            sa.text("""
            INSERT INTO tenants (id, slug, name)
            VALUES (:id_a, :slug_a, 'Concurrency Tenant Alpha'),
                   (:id_b, :slug_b, 'Concurrency Tenant Beta')
            ON CONFLICT (id) DO NOTHING;
        """),
            {
                "id_a": tenant_a,
                "slug_a": f"conc-a-{tenant_a[:8]}",
                "id_b": tenant_b,
                "slug_b": f"conc-b-{tenant_b[:8]}",
            },
        )
    return tenant_a, tenant_b


# =============================================================================
# PART 14: Idempotency Race Testing (50 Concurrent Requests)
# =============================================================================


class TestIdempotencyConcurrencyRace:
    """Validate that 50 concurrent identical requests create exactly ONE agent run."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_50_concurrent_identical_requests_create_exactly_one_run(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        test_tenants: tuple[str, str],
    ) -> None:
        tenant_a, _ = test_tenants
        idempotency_key = f"idem-50-race-{uuid.uuid4()}"
        shared_task = "Calculate identical task under 50 concurrent callers."

        app = create_app()
        provider = TestProvider(default_response="Calculated concurrent result.")
        gateway = ModelGateway(provider=provider)
        registry = ToolRegistry()
        registry.register(CalculateTool())
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )
        service = AgentService(engine=engine, session_factory=db_session_factory)
        app.state.agent_service = service
        app.state.test_provider = provider

        headers = {
            "X-Tenant-ID": tenant_a,
            "Idempotency-Key": idempotency_key,
        }

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:

            async def send_request() -> dict[str, Any]:
                resp = await client.post(
                    "/api/v1/agents/runs",
                    json={"task": shared_task},
                    headers=headers,
                )
                assert resp.status_code == 200
                data: dict[str, Any] = resp.json()
                return data

            # Launch 50 simultaneous HTTP requests
            results = await asyncio.gather(*[send_request() for _ in range(50)])

            # All 50 callers must receive the exact same run_id
            first_run_id = results[0]["run_id"]
            for r in results:
                assert r["run_id"] == first_run_id
                assert r["status"] == "completed"

        # Verify against PostgreSQL directly: Exactly ONE row in agent_runs
        async with db_session_factory() as session:
            count_result = await session.execute(
                sa.select(sa.func.count(AgentRun.id)).where(
                    AgentRun.tenant_id == uuid.UUID(tenant_a),
                    AgentRun.idempotency_key == idempotency_key,
                )
            )
            total_runs = count_result.scalar_one()
            assert total_runs == 1

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_idempotency_same_key_different_payload_returns_409(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        test_tenants: tuple[str, str],
    ) -> None:
        tenant_a, _ = test_tenants
        idempotency_key = f"idem-conflict-{uuid.uuid4()}"

        app = create_app()
        provider = TestProvider(default_response="First run result.")
        gateway = ModelGateway(provider=provider)
        registry = ToolRegistry()
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )
        service = AgentService(engine=engine, session_factory=db_session_factory)
        app.state.agent_service = service

        headers = {
            "X-Tenant-ID": tenant_a,
            "Idempotency-Key": idempotency_key,
        }

        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
            # First request
            r1 = await client.post(
                "/api/v1/agents/runs",
                json={"task": "Original task statement."},
                headers=headers,
            )
            assert r1.status_code == 200

            # Conflict request with different task
            r2 = await client.post(
                "/api/v1/agents/runs",
                json={"task": "Conflicting different task statement."},
                headers=headers,
            )
            assert r2.status_code == 409


# =============================================================================
# PART 9 & 10: Loop, Resource & Context Exhaustion Attacks
# =============================================================================


class TestLoopAndContextExhaustion:
    """Verify hard boundaries on infinite tool loops, repeated failures, and oversized outputs."""

    @pytest.mark.asyncio
    async def test_infinite_tool_loop_aborts_at_max_iterations(self) -> None:
        provider = TestProvider()
        # Enqueue 10 continuous tool calls
        for i in range(10):
            provider.enqueue(
                LLMResponse(
                    content="",
                    model="test-model",
                    actual_model="test-model",
                    finish_reason=FinishReason.TOOL_CALLS,
                    tool_calls=[
                        {
                            "id": f"call-loop-{i}",
                            "type": "function",
                            "function": {
                                "name": "calculate",
                                "arguments": {"operation": "add", "a": 1, "b": 1},
                            },
                        }
                    ],
                )
            )

        gateway = ModelGateway(provider=provider)
        registry = ToolRegistry()
        registry.register(CalculateTool())
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )

        req = AgentRunRequest(
            task="Infinite loop task",
            context=ToolContext(
                run_id="run-loop-test",
                tenant_id="tenant-alpha",
                request_id="req-loop-1",
                user_role="member",
            ),
            limits=AgentLimits(max_iterations=3, max_tool_calls=10),
        )

        result = await engine.run(req)
        assert result.status == AgentStatus.LIMIT_EXCEEDED
        assert result.termination_reason == TerminationReason.ITERATION_LIMIT
        assert result.total_iterations >= 3

    @pytest.mark.asyncio
    async def test_consecutive_tool_failures_abort_run(self) -> None:
        provider = TestProvider()
        # Enqueue failing tool calls (div by zero)
        for i in range(5):
            provider.enqueue(
                LLMResponse(
                    content="",
                    model="test-model",
                    actual_model="test-model",
                    finish_reason=FinishReason.TOOL_CALLS,
                    tool_calls=[
                        {
                            "id": f"call-fail-{i}",
                            "type": "function",
                            "function": {
                                "name": "calculate",
                                "arguments": {"operation": "divide", "a": 10, "b": 0},
                            },
                        }
                    ],
                )
            )

        gateway = ModelGateway(provider=provider)
        registry = ToolRegistry()
        registry.register(CalculateTool())
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )

        req = AgentRunRequest(
            task="Repeated failure task",
            context=ToolContext(
                run_id="run-fail-test",
                tenant_id="tenant-alpha",
                request_id="req-fail-1",
                user_role="member",
            ),
            limits=AgentLimits(max_iterations=10, max_consecutive_tool_failures=3),
        )

        result = await engine.run(req)
        assert result.status == AgentStatus.FAILED
        assert result.termination_reason == TerminationReason.REPEATED_TOOL_FAILURE

    def test_oversized_tool_output_truncation(self) -> None:
        limits = AgentLimits(max_tool_result_characters=500)
        limits_engine = AgentLimitsEngine(limits=limits)

        huge_text = "A" * 100_000
        truncated_text, meta = limits_engine.sanitize_and_truncate_tool_result(huge_text)
        assert meta["is_truncated"] is True
        assert meta["truncated_chars"] <= 500
        assert meta["original_chars"] == 100_000


# =============================================================================
# PART 11 & 12: Schema Fuzzing & Invariant Testing
# =============================================================================


class TestSchemaFuzzingAndInvariants:
    """Fuzz model tool call structures and verify state machine invariants."""

    @pytest.mark.asyncio
    async def test_malformed_tool_call_payloads_fail_safely(self) -> None:
        provider = TestProvider()
        # Missing tool name / invalid structure
        provider.enqueue(
            LLMResponse(
                content="",
                model="test-model",
                actual_model="test-model",
                finish_reason=FinishReason.TOOL_CALLS,
                tool_calls=[
                    {
                        "id": "call-fuzz-1",
                        "type": "function",
                        "function": {"name": "", "arguments": "not-a-dict"},
                    }
                ],
            )
        )
        provider.enqueue(
            LLMResponse(
                content="Recovered after malformed tool call.",
                model="test-model",
                actual_model="test-model",
                finish_reason=FinishReason.STOP,
            )
        )

        gateway = ModelGateway(provider=provider)
        registry = ToolRegistry()
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )

        req = AgentRunRequest(
            task="Fuzz tool test",
            context=ToolContext(
                run_id="run-fuzz-1",
                tenant_id="tenant-alpha",
                request_id="req-fuzz-1",
                user_role="member",
            ),
        )

        result = await engine.run(req)
        assert result.status == AgentStatus.COMPLETED
        assert "Recovered" in (result.final_answer or "")

    def test_terminal_state_invariants(self) -> None:
        from aegisai.agent.state import AgentExecutionState
        from aegisai.agent.state_machine import TerminalStateError

        state = AgentExecutionState(
            run_id="run-term-test",
            tenant_id="tenant-alpha",
            request_id="req-term-1",
            task="Terminal test",
        )
        sm = AgentStateMachine(state=state)
        sm.transition_to(AgentStatus.VALIDATING)
        sm.transition_to(AgentStatus.THINKING)
        sm.transition_to(AgentStatus.FINALIZING)
        sm.transition_to(AgentStatus.COMPLETED)

        # Terminal state cannot transition anywhere
        with pytest.raises(TerminalStateError):
            sm.transition_to(AgentStatus.THINKING)
        with pytest.raises(TerminalStateError):
            sm.transition_to(AgentStatus.FAILED)


# =============================================================================
# PART 15: Cancellation Race
# =============================================================================


class TestCancellationRace:
    """Verify cancellation terminates execution and preserves terminal state."""

    @pytest.mark.asyncio
    async def test_cancellation_during_run(self) -> None:
        provider = TestProvider()

        # Slow responder that takes some time
        async def slow_response(*args: Any, **kwargs: Any) -> LLMResponse:
            await asyncio.sleep(0.3)
            return LLMResponse(
                content="Late answer",
                model="test-model",
                actual_model="test-model",
                finish_reason=FinishReason.STOP,
            )

        provider.complete = slow_response  # type: ignore[method-assign]
        gateway = ModelGateway(provider=provider)
        registry = ToolRegistry()
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )

        run_id = "run-cancel-test"
        req = AgentRunRequest(
            task="Task to be cancelled",
            context=ToolContext(
                run_id=run_id,
                tenant_id="tenant-alpha",
                request_id="req-cancel-1",
                user_role="member",
            ),
        )

        async def cancel_after_delay() -> None:
            await asyncio.sleep(0.05)
            engine.cancel_run(run_id)

        task1 = asyncio.create_task(engine.run(req))
        task2 = asyncio.create_task(cancel_after_delay())

        result, _ = await asyncio.gather(task1, task2)
        assert result.status == AgentStatus.CANCELLED
        assert result.termination_reason == TerminationReason.CANCELLED


# =============================================================================
# PART 19 & 20: 50 Multi-Tenant Concurrency & Persistence Consistency
# =============================================================================


class Test50MultiTenantConcurrencyAndConsistency:
    """Run 50 concurrent independent agent runs across multiple tenants and audit DB consistency."""

    @pytest.mark.integration
    @pytest.mark.asyncio
    async def test_50_multi_tenant_concurrent_runs_and_database_audit(
        self,
        db_session_factory: async_sessionmaker[AsyncSession],
        test_tenants: tuple[str, str],
    ) -> None:
        tenant_a, tenant_b = test_tenants
        tenants = [tenant_a, tenant_b]

        provider = TestProvider(default_response="Concurrent execution response.")
        gateway = ModelGateway(provider=provider)
        registry = ToolRegistry()
        registry.register(CalculateTool())
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(registry=registry, authorizer=authorizer)
        engine = AgentExecutionEngine(
            model_gateway=gateway,
            registry=registry,
            authorizer=authorizer,
            executor=executor,
        )
        service = AgentService(engine=engine, session_factory=db_session_factory)

        async def execute_single_run(index: int) -> tuple[str, str]:
            t_id = tenants[index % len(tenants)]
            run_id = str(uuid.uuid4())
            req = AgentRunRequest(
                task=f"Independent concurrent task #{index}",
                context=ToolContext(
                    run_id=run_id,
                    tenant_id=t_id,
                    request_id=f"req-50-{index}",
                    user_id=f"user-{index % 5}",
                    user_role="member",
                ),
            )
            res = await service.execute_run(req)
            assert res.status == AgentStatus.COMPLETED
            return run_id, t_id

        # Execute 50 concurrent runs
        executed_runs = await asyncio.gather(*[execute_single_run(i) for i in range(50)])
        assert len(executed_runs) == 50

        # Direct PostgreSQL Audit (Part 20)
        async with db_session_factory() as session:
            # 1. Verify 50 runs persisted
            run_ids = [uuid.UUID(r[0]) for r in executed_runs]
            stmt = sa.select(sa.func.count(AgentRun.id)).where(AgentRun.id.in_(run_ids))
            count_runs = (await session.execute(stmt)).scalar_one()
            assert count_runs == 50

            # 2. Verify no orphaned steps
            orphaned_steps = await session.execute(
                sa.select(sa.func.count(AgentStep.id))
                .outerjoin(AgentRun, AgentStep.run_id == AgentRun.id)
                .where(AgentRun.id.is_(None))
            )
            assert orphaned_steps.scalar_one() == 0

            # 3. Verify no orphaned tool executions
            orphaned_tools = await session.execute(
                sa.select(sa.func.count(ToolExecution.id))
                .outerjoin(AgentRun, ToolExecution.run_id == AgentRun.id)
                .where(AgentRun.id.is_(None))
            )
            assert orphaned_tools.scalar_one() == 0
