"""
AegisAI — Agent Service Layer (Phase 4.5)

Orchestrates agent execution with persistence, tenant isolation, and idempotency guarantees.

Invariants:
- Does NOT contain HTTP or SQL logic directly.
- Handles idempotency checks before execution.
- Dispatches to AgentExecutionEngine and records lifecycle events to AgentRunRecorder.
- Strictly tenant-scoped operations.
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegisai.agent.engine import (
    AgentExecutionEngine,
    AgentRunRequest,
    AgentRunResult,
)
from aegisai.agent.persistence.recorder import (
    AgentRunRecorder,
    PostgresAgentRunRecorder,
)
from aegisai.agent.persistence.repository import AgentRunRepository
from aegisai.agent.state import AgentStatus, TerminationReason
from aegisai.database.models import AgentRun, AgentStep
from aegisai.errors import ConflictError, NotFoundError
from aegisai.logging import get_logger

logger = get_logger(__name__)


# ─── Service Exceptions ───────────────────────────────────────────────────────


class IdempotencyConflictError(ConflictError):
    """The idempotency key was previously used with a different task payload."""

    message = "Idempotency key was previously used with different request parameters."


class RunNotFoundError(NotFoundError):
    """The requested agent run does not exist under the tenant scope."""

    message = "Agent run not found."


# ─── Data Transfer Objects ────────────────────────────────────────────────────


class AgentStepDTO(BaseModel):
    """Sanitized step audit data transfer object."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    step_id: str
    run_id: str
    tenant_id: str
    sequence_number: int
    iteration: int
    step_type: str
    tool_call_id: str | None = None
    tool_name: str | None = None
    status: str | None = None
    latency_ms: int | None = None
    error_type: str | None = None
    args_hash: str | None = None
    result_truncated: bool | None = None
    tokens_used: int | None = None
    created_at: datetime

    @classmethod
    def from_orm(cls, step: AgentStep) -> AgentStepDTO:
        return cls(
            step_id=str(step.id),
            run_id=str(step.run_id),
            tenant_id=str(step.tenant_id),
            sequence_number=step.sequence_number,
            iteration=step.iteration,
            step_type=step.step_type,
            tool_call_id=step.tool_call_id,
            tool_name=step.tool_name,
            status=step.status,
            latency_ms=step.latency_ms,
            error_type=step.error_type,
            args_hash=step.args_hash,
            result_truncated=step.result_truncated,
            tokens_used=step.tokens_used,
            created_at=step.created_at,
        )


class AgentRunDTO(BaseModel):
    """Persistent agent run data transfer object."""

    model_config = ConfigDict(from_attributes=True, extra="forbid")

    run_id: str
    tenant_id: str
    request_id: str
    user_id: str | None = None
    user_role: str = "member"
    task: str
    status: str
    termination_reason: str | None = None
    final_answer: str | None = None
    total_iterations: int = 0
    total_tool_calls: int = 0
    total_tokens: int = 0
    total_cost_usd: float | None = None
    cost_known: bool = True
    execution_time_ms: int | None = None
    idempotency_key: str | None = None
    model_name: str | None = None
    created_at: datetime
    started_at: datetime | None = None
    completed_at: datetime | None = None

    @classmethod
    def from_orm(cls, run: AgentRun) -> AgentRunDTO:
        return cls(
            run_id=str(run.id),
            tenant_id=str(run.tenant_id),
            request_id=run.request_id,
            user_id=run.user_id,
            user_role=run.user_role,
            task=run.task,
            status=run.status,
            termination_reason=run.termination_reason,
            final_answer=run.final_answer,
            total_iterations=run.total_iterations,
            total_tool_calls=run.total_tool_calls,
            total_tokens=run.total_tokens,
            total_cost_usd=run.total_cost_usd,
            cost_known=run.cost_known,
            execution_time_ms=run.execution_time_ms,
            idempotency_key=run.idempotency_key,
            model_name=run.model_name,
            created_at=run.created_at,
            started_at=run.started_at,
            completed_at=run.completed_at,
        )


# ─── Service Implementation ───────────────────────────────────────────────────


_DEFAULT_PROCESS_OWNER_ID: str = f"worker_{os.getpid()}_{uuid.uuid4().hex[:8]}"


class AgentService:
    """Application service for agent run execution and lifecycle persistence."""

    def __init__(
        self,
        engine: AgentExecutionEngine,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
        repository: AgentRunRepository | None = None,
        recorder: AgentRunRecorder | None = None,
        owner_id: str | None = None,
        lease_timeout_seconds: int = 900,
    ) -> None:
        self.engine = engine
        self.session_factory = session_factory
        self.repository = repository or AgentRunRepository()
        self.recorder = recorder or (
            PostgresAgentRunRecorder(session_factory=session_factory, repository=self.repository)
            if session_factory
            else None
        )
        self.owner_id = owner_id or _DEFAULT_PROCESS_OWNER_ID
        self.lease_timeout_seconds = lease_timeout_seconds

    async def execute_run(
        self,
        request: AgentRunRequest,
        *,
        idempotency_key: str | None = None,
    ) -> AgentRunResult:
        """Execute an agent run with idempotency checking and audit persistence."""
        tenant_id = request.context.tenant_id
        run_id = request.context.run_id

        # 1. Idempotency check if session_factory is configured
        if idempotency_key and self.session_factory:
            async with self.session_factory() as session:
                existing = await self.repository.get_run_by_idempotency(
                    session,
                    tenant_id=tenant_id,
                    idempotency_key=idempotency_key,
                )
                if existing:
                    # Check task match
                    if existing.task.strip() == request.task.strip():
                        logger.info(
                            "agent_idempotent_run_reused",
                            run_id=str(existing.id),
                            tenant_id=tenant_id,
                            idempotency_key=idempotency_key,
                        )
                        return AgentRunResult(
                            run_id=str(existing.id),
                            tenant_id=str(existing.tenant_id),
                            status=AgentStatus(existing.status)
                            if existing.status in AgentStatus.__members__.values()
                            else AgentStatus.COMPLETED,
                            final_answer=existing.final_answer,
                            termination_reason=TerminationReason(existing.termination_reason)
                            if existing.termination_reason
                            else None,
                            total_iterations=existing.total_iterations,
                            total_tool_calls=existing.total_tool_calls,
                            total_tokens_used=existing.total_tokens,
                            total_cost_usd=existing.total_cost_usd,
                            is_cost_known=existing.cost_known,
                            execution_time_seconds=(existing.execution_time_ms or 0) / 1000.0,
                        )
                    logger.warning(
                        "agent_idempotency_conflict_detected",
                        tenant_id=tenant_id,
                        idempotency_key=idempotency_key,
                    )
                    raise IdempotencyConflictError(
                        f"Idempotency key '{idempotency_key}' was used with a different task."
                    )

        # 2. Record initial running state
        if self.recorder:
            try:
                await self.recorder.record_run_created(
                    run_id=run_id,
                    tenant_id=tenant_id,
                    request_id=request.context.request_id,
                    task=request.task,
                    user_id=request.context.user_id,
                    user_role=request.context.user_role,
                    idempotency_key=idempotency_key,
                    model_name=request.model,
                    owner_id=self.owner_id,
                    lease_timeout_seconds=self.lease_timeout_seconds,
                )
            except Exception as exc:
                # Handle concurrent idempotency race condition gracefully
                if idempotency_key and self.session_factory:
                    async with self.session_factory() as session:
                        existing = await self.repository.get_run_by_idempotency(
                            session,
                            tenant_id=tenant_id,
                            idempotency_key=idempotency_key,
                        )
                        if existing:
                            if existing.task.strip() == request.task.strip():
                                logger.info(
                                    "agent_idempotent_run_recovered_from_race",
                                    run_id=str(existing.id),
                                    tenant_id=tenant_id,
                                    idempotency_key=idempotency_key,
                                )
                                return AgentRunResult(
                                    run_id=str(existing.id),
                                    tenant_id=str(existing.tenant_id),
                                    status=AgentStatus(existing.status)
                                    if existing.status in AgentStatus.__members__.values()
                                    else AgentStatus.COMPLETED,
                                    final_answer=existing.final_answer,
                                    termination_reason=TerminationReason(
                                        existing.termination_reason
                                    )
                                    if existing.termination_reason
                                    else None,
                                    total_iterations=existing.total_iterations,
                                    total_tool_calls=existing.total_tool_calls,
                                    total_tokens_used=existing.total_tokens,
                                    total_cost_usd=existing.total_cost_usd,
                                    is_cost_known=existing.cost_known,
                                    execution_time_seconds=(existing.execution_time_ms or 0)
                                    / 1000.0,
                                )
                            raise IdempotencyConflictError(
                                f"Idempotency key '{idempotency_key}' was used with different task."
                            ) from exc
                raise

        # 3. Inject heartbeat callback and execute via Engine.
        # Build a new request with the callback — avoids mutating the caller's object.
        # The callback is a closure over the run context; the engine stays SQL-free.
        run_request = request
        if self.recorder:
            _recorder = self.recorder
            _owner_id = self.owner_id
            _run_id = run_id
            _tenant_id = tenant_id

            async def _heartbeat_callback() -> None:
                await _recorder.record_heartbeat(
                    run_id=_run_id,
                    tenant_id=_tenant_id,
                    owner_id=_owner_id,
                )

            run_request = request.model_copy(update={"heartbeat_callback": _heartbeat_callback})

        result = await self.engine.run(run_request)

        # 4. Record terminal completion/failure
        if self.recorder:
            await self.recorder.record_run_completed(result=result)

        return result

    async def get_run(self, *, tenant_id: str, run_id: str) -> AgentRunDTO:
        """Retrieve a specific run verifying tenant ownership."""
        if not self.session_factory:
            raise RuntimeError("Database session factory is not configured on AgentService.")

        async with self.session_factory() as session:
            run = await self.repository.get_run(session, tenant_id=tenant_id, run_id=run_id)
            if not run:
                raise RunNotFoundError(f"Agent run '{run_id}' not found for tenant.")
            return AgentRunDTO.from_orm(run)

    async def get_run_steps(self, *, tenant_id: str, run_id: str) -> list[AgentStepDTO]:
        """Retrieve all sanitized step trajectories for a run under tenant isolation."""
        if not self.session_factory:
            raise RuntimeError("Database session factory is not configured on AgentService.")

        async with self.session_factory() as session:
            # Check run exists under tenant first
            run = await self.repository.get_run(session, tenant_id=tenant_id, run_id=run_id)
            if not run:
                raise RunNotFoundError(f"Agent run '{run_id}' not found for tenant.")

            steps = await self.repository.get_steps(session, tenant_id=tenant_id, run_id=run_id)
            return [AgentStepDTO.from_orm(s) for s in steps]

    async def list_runs(
        self,
        *,
        tenant_id: str,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
    ) -> list[AgentRunDTO]:
        """List tenant-owned runs."""
        if not self.session_factory:
            raise RuntimeError("Database session factory is not configured on AgentService.")

        async with self.session_factory() as session:
            runs = await self.repository.list_runs(
                session,
                tenant_id=tenant_id,
                limit=limit,
                offset=offset,
                status=status,
            )
            return [AgentRunDTO.from_orm(r) for r in runs]

    async def heartbeat(self, *, tenant_id: str, run_id: str) -> bool:
        """Atomically renew heartbeat for active run lease."""
        if self.recorder:
            return await self.recorder.record_heartbeat(
                run_id=run_id,
                tenant_id=tenant_id,
                owner_id=self.owner_id,
            )
        return False

    async def reconcile_stale_runs(
        self,
        *,
        stale_threshold: datetime,
        tenant_id: str | None = None,
        limit: int = 100,
    ) -> list[str]:
        """Find and transition abandoned RUNNING runs to FAILED (WORKER_LOST)."""
        if not self.session_factory:
            return []

        reconciled_run_ids: list[str] = []
        async with self.session_factory() as session:
            stale_candidates = await self.repository.find_stale_runs(
                session,
                stale_threshold=stale_threshold,
                tenant_id=tenant_id,
                limit=limit,
            )
            for candidate in stale_candidates:
                r_id_str = str(candidate.id)
                success = await self.repository.reconcile_stale_run(
                    session,
                    run_id=candidate.id,
                    stale_threshold=stale_threshold,
                    termination_reason=TerminationReason.WORKER_LOST.value,
                    tenant_id=candidate.tenant_id,
                )
                if success:
                    await session.commit()
                    reconciled_run_ids.append(r_id_str)
                    logger.info(
                        "agent_run_abandoned_reconciled",
                        run_id=r_id_str,
                        tenant_id=str(candidate.tenant_id),
                        previous_status="running",
                        new_status="failed",
                        termination_reason=TerminationReason.WORKER_LOST.value,
                    )
        return reconciled_run_ids
