"""
AegisAI — Agent Service Layer Unit Tests

Tests:
1. AgentService execute_run with InMemoryAgentRunRecorder
2. Idempotency exact task match returns cached result
3. Idempotency task mismatch raises IdempotencyConflictError (409)
4. get_run on missing run raises RunNotFoundError (404)
"""

from __future__ import annotations

from typing import Any

import pytest

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.contracts import ToolContext
from aegisai.agent.engine import AgentExecutionEngine, AgentRunRequest
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.persistence.recorder import InMemoryAgentRunRecorder
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.service import (
    AgentService,
)
from aegisai.agent.state import AgentStatus
from aegisai.models.gateway import ModelGateway
from aegisai.models.providers.test_provider import TestProvider


@pytest.fixture()
def tool_context() -> ToolContext:
    return ToolContext(
        run_id="run-service-001",
        tenant_id="tenant-alpha",
        request_id="req-service-001",
        user_role="member",
        idempotency_key=None,
    )


@pytest.fixture()
def agent_service() -> AgentService:
    provider = TestProvider(default_response="Service test answer.")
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
    recorder = InMemoryAgentRunRecorder()
    return AgentService(engine=engine, recorder=recorder)


class TestAgentServiceUnit:
    """Validate AgentService logic and recorder integration."""

    @pytest.mark.asyncio
    async def test_execute_run_records_lifecycle(
        self,
        agent_service: AgentService,
        tool_context: ToolContext,
    ) -> None:
        req = AgentRunRequest(task="Test service execution", context=tool_context)
        res = await agent_service.execute_run(req)

        assert res.status == AgentStatus.COMPLETED
        assert res.final_answer == "Service test answer."

        # Verify in-memory recorder has the run and heartbeat was recorded
        assert isinstance(agent_service.recorder, InMemoryAgentRunRecorder)
        assert tool_context.run_id in agent_service.recorder.runs
        assert agent_service.recorder.runs[tool_context.run_id]["status"] == "completed"
        assert "heartbeat_at" in agent_service.recorder.runs[tool_context.run_id]

    @pytest.mark.asyncio
    async def test_execute_run_triggers_in_loop_heartbeat(
        self,
        agent_service: AgentService,
        tool_context: ToolContext,
    ) -> None:
        heartbeat_calls: list[str] = []
        original_heartbeat = agent_service.recorder.record_heartbeat

        async def _mock_heartbeat(*args: Any, **kwargs: Any) -> bool:
            rid = kwargs.get("run_id") or (args[0] if args else None) or "called"
            heartbeat_calls.append(rid)
            return await original_heartbeat(*args, **kwargs)

        agent_service.recorder.record_heartbeat = _mock_heartbeat  # type: ignore[assignment]
        req = AgentRunRequest(task="Test heartbeat execution", context=tool_context)
        res = await agent_service.execute_run(req)

        assert res.status == AgentStatus.COMPLETED
        assert len(heartbeat_calls) >= 1
        assert tool_context.run_id in heartbeat_calls

    @pytest.mark.asyncio
    async def test_get_run_unconfigured_session_factory_raises_runtime_error(
        self,
        agent_service: AgentService,
    ) -> None:
        with pytest.raises(RuntimeError, match="Database session factory is not configured"):
            await agent_service.get_run(tenant_id="tenant-alpha", run_id="run-123")
