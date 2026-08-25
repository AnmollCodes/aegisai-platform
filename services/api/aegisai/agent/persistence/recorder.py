"""
AegisAI — Agent Persistence & Audit Recorders

Decouples the execution engine from direct SQL statements via a clean recorder protocol.

Implementations:
- PostgresAgentRunRecorder: Persists runs, steps, and tool audits directly to PostgreSQL.
- InMemoryAgentRunRecorder: Thread-safe in-memory store for unit testing.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegisai.agent.engine import AgentRunResult
from aegisai.agent.persistence.repository import AgentRunRepository
from aegisai.agent.state import AgentStepRecord
from aegisai.agent.tool import ToolExecutionResult
from aegisai.logging import get_logger

logger = get_logger(__name__)


@runtime_checkable
class AgentRunRecorder(Protocol):
    """Protocol for recording agent lifecycle, step events, and tool audits."""

    async def record_run_created(
        self,
        *,
        run_id: str,
        tenant_id: str,
        request_id: str,
        task: str,
        user_id: str | None = None,
        user_role: str = "member",
        idempotency_key: str | None = None,
        model_name: str | None = None,
        owner_id: str | None = None,
        lease_timeout_seconds: int = 900,
    ) -> None: ...

    async def record_heartbeat(
        self,
        *,
        run_id: str,
        tenant_id: str,
        owner_id: str,
    ) -> bool: ...

    async def record_step(
        self,
        *,
        run_id: str,
        tenant_id: str,
        step: AgentStepRecord,
        sequence_number: int,
    ) -> None: ...

    async def record_tool_execution(
        self,
        *,
        run_id: str,
        tenant_id: str,
        tool_result: ToolExecutionResult,
        risk_level: str = "deterministic",
        tool_version: str = "1.0.0",
        step_id: str | None = None,
    ) -> None: ...

    async def record_run_completed(self, *, result: AgentRunResult) -> None: ...


# ─── PostgreSQL Implementation ────────────────────────────────────────────────


class PostgresAgentRunRecorder:
    """PostgreSQL-backed audit and lifecycle recorder."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        repository: AgentRunRepository | None = None,
    ) -> None:
        self.session_factory = session_factory
        self.repository = repository or AgentRunRepository()

    async def record_run_created(
        self,
        *,
        run_id: str,
        tenant_id: str,
        request_id: str,
        task: str,
        user_id: str | None = None,
        user_role: str = "member",
        idempotency_key: str | None = None,
        model_name: str | None = None,
        owner_id: str | None = None,
        lease_timeout_seconds: int = 900,
    ) -> None:
        """Persist new AgentRun in running state with lease ownership."""
        try:
            async with self.session_factory() as session, session.begin():
                await self.repository.create_run(
                    session,
                    run_id=run_id,
                    tenant_id=tenant_id,
                    request_id=request_id,
                    task=task,
                    user_id=user_id,
                    user_role=user_role,
                    status="running",
                    idempotency_key=idempotency_key,
                    model_name=model_name,
                    owner_id=owner_id,
                    lease_timeout_seconds=lease_timeout_seconds,
                )
            logger.info(
                "agent_run_created_persisted",
                run_id=run_id,
                tenant_id=tenant_id,
                owner_id=owner_id,
            )
        except Exception as e:
            logger.error("agent_run_created_persist_failed", run_id=run_id, error=str(e))
            raise

    async def record_heartbeat(
        self,
        *,
        run_id: str,
        tenant_id: str,
        owner_id: str,
    ) -> bool:
        """Atomically refresh heartbeat_at timestamp for an active run."""
        try:
            async with self.session_factory() as session, session.begin():
                refreshed = await self.repository.heartbeat_run(
                    session,
                    tenant_id=tenant_id,
                    run_id=run_id,
                    owner_id=owner_id,
                )
            if refreshed:
                logger.debug("agent_heartbeat_renewed", run_id=run_id, owner_id=owner_id)
            return refreshed
        except Exception as e:
            logger.warning(
                "agent_heartbeat_failed",
                run_id=run_id,
                owner_id=owner_id,
                error=str(e),
            )
            return False

    async def record_step(
        self,
        *,
        run_id: str,
        tenant_id: str,
        step: AgentStepRecord,
        sequence_number: int,
    ) -> None:
        """Persist an individual agent step."""
        try:
            async with self.session_factory() as session, session.begin():
                await self.repository.append_step(
                    session,
                    step_id=step.step_id,
                    run_id=run_id,
                    tenant_id=tenant_id,
                    sequence_number=sequence_number,
                    iteration=step.iteration,
                    step_type=step.step_type,
                    tool_call_id=step.tool_call_id,
                    tool_name=step.tool_name,
                    status="success" if step.is_success else "failed",
                    latency_ms=step.latency_ms,
                    error_type=step.error_type,
                    tokens_used=step.tokens_used,
                )
        except Exception as e:
            logger.error(
                "agent_step_persist_failed", run_id=run_id, step_id=step.step_id, error=str(e)
            )
            raise

    async def record_tool_execution(
        self,
        *,
        run_id: str,
        tenant_id: str,
        tool_result: ToolExecutionResult,
        risk_level: str = "deterministic",
        tool_version: str = "1.0.0",
        step_id: str | None = None,
    ) -> None:
        """Persist a tool execution record."""
        try:
            async with self.session_factory() as session, session.begin():
                await self.repository.append_tool_execution(
                    session,
                    run_id=run_id,
                    tenant_id=tenant_id,
                    step_id=step_id,
                    tool_call_id=tool_result.tool_call_id,
                    tool_name=tool_result.tool_name,
                    tool_version=tool_version,
                    risk_level=risk_level,
                    status=str(tool_result.status),
                    latency_ms=tool_result.latency_ms,
                    result_truncated=tool_result.is_truncated,
                    original_result_characters=tool_result.original_result_characters,
                    returned_result_characters=tool_result.returned_result_characters,
                    error_type=str(tool_result.status) if tool_result.status != "success" else None,
                )
        except Exception as e:
            logger.error(
                "tool_execution_persist_failed",
                run_id=run_id,
                tool_name=tool_result.tool_name,
                error=str(e),
            )
            raise

    async def record_run_completed(self, *, result: AgentRunResult) -> None:
        """Persist terminal status and metrics for an agent run."""
        try:
            async with self.session_factory() as session, session.begin():
                # Also persist any unpersisted steps from step_history
                for idx, step in enumerate(result.step_history, start=1):
                    await self.repository.append_step(
                        session,
                        step_id=step.step_id,
                        run_id=result.run_id,
                        tenant_id=result.tenant_id,
                        sequence_number=idx,
                        iteration=step.iteration,
                        step_type=step.step_type,
                        tool_call_id=step.tool_call_id,
                        tool_name=step.tool_name,
                        status="success" if step.is_success else "failed",
                        latency_ms=step.latency_ms,
                        error_type=step.error_type,
                        tokens_used=step.tokens_used,
                    )

                execution_time_ms = int(result.execution_time_seconds * 1000)
                await self.repository.complete_run(
                    session,
                    tenant_id=result.tenant_id,
                    run_id=result.run_id,
                    status=str(result.status),
                    termination_reason=str(result.termination_reason)
                    if result.termination_reason
                    else None,
                    final_answer=result.final_answer,
                    total_iterations=result.total_iterations,
                    total_tool_calls=result.total_tool_calls,
                    total_tokens=result.total_tokens_used,
                    total_cost_usd=result.total_cost_usd,
                    cost_known=result.is_cost_known,
                    execution_time_ms=execution_time_ms,
                )
            logger.info(
                "agent_run_completed_persisted",
                run_id=result.run_id,
                tenant_id=result.tenant_id,
                status=str(result.status),
            )
        except Exception as e:
            logger.error("agent_run_completed_persist_failed", run_id=result.run_id, error=str(e))
            raise


# ─── In-Memory Implementation ─────────────────────────────────────────────────


class InMemoryAgentRunRecorder:
    """Thread/async-safe in-memory recorder for isolated testing."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}
        self.steps: dict[str, list[dict[str, Any]]] = {}
        self.tool_executions: dict[str, list[dict[str, Any]]] = {}
        self._lock = asyncio.Lock()

    async def record_run_created(
        self,
        *,
        run_id: str,
        tenant_id: str,
        request_id: str,
        task: str,
        user_id: str | None = None,
        user_role: str = "member",
        idempotency_key: str | None = None,
        model_name: str | None = None,
        owner_id: str | None = None,
        lease_timeout_seconds: int = 900,
    ) -> None:
        async with self._lock:
            self.runs[run_id] = {
                "run_id": run_id,
                "tenant_id": tenant_id,
                "request_id": request_id,
                "task": task,
                "user_id": user_id,
                "user_role": user_role,
                "status": "running",
                "idempotency_key": idempotency_key,
                "model_name": model_name,
                "owner_id": owner_id,
                "lease_timeout_seconds": lease_timeout_seconds,
            }
            self.steps[run_id] = []
            self.tool_executions[run_id] = []

    async def record_heartbeat(
        self,
        *,
        run_id: str,
        tenant_id: str,
        owner_id: str,
    ) -> bool:
        async with self._lock:
            if run_id in self.runs and self.runs[run_id]["status"] == "running":
                self.runs[run_id]["heartbeat_at"] = datetime.now(UTC)
                return True
            return False

    async def record_step(
        self,
        *,
        run_id: str,
        tenant_id: str,
        step: AgentStepRecord,
        sequence_number: int,
    ) -> None:
        async with self._lock:
            if run_id not in self.steps:
                self.steps[run_id] = []
            self.steps[run_id].append(
                {
                    "step_id": step.step_id,
                    "sequence_number": sequence_number,
                    "iteration": step.iteration,
                    "step_type": step.step_type,
                    "tool_name": step.tool_name,
                    "is_success": step.is_success,
                }
            )

    async def record_tool_execution(
        self,
        *,
        run_id: str,
        tenant_id: str,
        tool_result: ToolExecutionResult,
        risk_level: str = "deterministic",
        tool_version: str = "1.0.0",
        step_id: str | None = None,
    ) -> None:
        async with self._lock:
            if run_id not in self.tool_executions:
                self.tool_executions[run_id] = []
            self.tool_executions[run_id].append(
                {
                    "tool_call_id": tool_result.tool_call_id,
                    "tool_name": tool_result.tool_name,
                    "status": str(tool_result.status),
                    "latency_ms": tool_result.latency_ms,
                }
            )

    async def record_run_completed(self, *, result: AgentRunResult) -> None:
        async with self._lock:
            if result.run_id in self.runs:
                self.runs[result.run_id]["status"] = str(result.status)
                self.runs[result.run_id]["final_answer"] = result.final_answer
                self.runs[result.run_id]["termination_reason"] = (
                    str(result.termination_reason) if result.termination_reason else None
                )
