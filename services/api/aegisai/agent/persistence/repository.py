"""
AegisAI — Agent Run Repository (PostgreSQL / SQLAlchemy)

Provides strictly tenant-scoped data access for:
- AgentRun
- AgentStep
- ToolExecution

Invariants:
- Every query MUST filter by tenant_id.
- No cross-tenant reads or updates.
- Idempotency uniqueness enforced at the DB level.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import AgentRun, AgentStep, ToolExecution
from aegisai.logging import get_logger

logger = get_logger(__name__)


class AgentRunRepository:
    """PostgreSQL repository for agent runs, steps, and tool execution audit records."""

    async def create_run(
        self,
        session: AsyncSession,
        *,
        run_id: str | uuid.UUID,
        tenant_id: str | uuid.UUID,
        request_id: str,
        task: str,
        user_id: str | None = None,
        user_role: str = "member",
        status: str = "running",
        idempotency_key: str | None = None,
        model_name: str | None = None,
        started_at: datetime | None = None,
        owner_id: str | None = None,
        lease_acquired_at: datetime | None = None,
        heartbeat_at: datetime | None = None,
        lease_timeout_seconds: int = 900,
    ) -> AgentRun:
        """Insert a new AgentRun record under tenant ownership with lease tracking."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id
        now_utc = started_at or datetime.now(UTC)

        run = AgentRun(
            id=r_id,
            tenant_id=t_id,
            request_id=request_id,
            user_id=user_id,
            user_role=user_role,
            task=task,
            status=status,
            idempotency_key=idempotency_key,
            model_name=model_name,
            started_at=now_utc,
            owner_id=owner_id,
            lease_acquired_at=lease_acquired_at or (now_utc if owner_id else None),
            heartbeat_at=heartbeat_at or (now_utc if owner_id else None),
            lease_timeout_seconds=lease_timeout_seconds,
        )
        session.add(run)
        await session.flush()
        return run

    async def get_run(
        self,
        session: AsyncSession,
        *,
        tenant_id: str | uuid.UUID,
        run_id: str | uuid.UUID,
    ) -> AgentRun | None:
        """Fetch an AgentRun strictly filtered by tenant_id and run_id."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id

        stmt = sa.select(AgentRun).where(
            AgentRun.id == r_id,
            AgentRun.tenant_id == t_id,
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_run_by_idempotency(
        self,
        session: AsyncSession,
        *,
        tenant_id: str | uuid.UUID,
        idempotency_key: str,
    ) -> AgentRun | None:
        """Fetch an existing run matching (tenant_id, idempotency_key)."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id

        stmt = sa.select(AgentRun).where(
            AgentRun.tenant_id == t_id,
            AgentRun.idempotency_key == idempotency_key,
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def complete_run(
        self,
        session: AsyncSession,
        *,
        tenant_id: str | uuid.UUID,
        run_id: str | uuid.UUID,
        status: str,
        termination_reason: str | None,
        final_answer: str | None,
        total_iterations: int,
        total_tool_calls: int,
        total_tokens: int,
        total_cost_usd: float | None,
        cost_known: bool,
        execution_time_ms: int | None,
        completed_at: datetime | None = None,
    ) -> AgentRun | None:
        """Update a run with its final execution results and terminal status."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id

        stmt = (
            sa.update(AgentRun)
            .where(AgentRun.id == r_id, AgentRun.tenant_id == t_id)
            .values(
                status=status,
                termination_reason=termination_reason,
                final_answer=final_answer,
                total_iterations=total_iterations,
                total_tool_calls=total_tool_calls,
                total_tokens=total_tokens,
                total_cost_usd=total_cost_usd,
                cost_known=cost_known,
                execution_time_ms=execution_time_ms,
                completed_at=completed_at or datetime.now(UTC),
            )
            .returning(AgentRun)
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def acquire_run_lease(
        self,
        session: AsyncSession,
        *,
        tenant_id: str | uuid.UUID,
        run_id: str | uuid.UUID,
        owner_id: str,
        lease_timeout_seconds: int = 900,
        now: datetime | None = None,
    ) -> bool:
        """Atomically acquire execution lease on an active RUNNING run."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id
        now_utc = now or datetime.now(UTC)

        stmt = (
            sa.update(AgentRun)
            .where(
                AgentRun.id == r_id,
                AgentRun.tenant_id == t_id,
                AgentRun.status == "running",
            )
            .values(
                owner_id=owner_id,
                lease_acquired_at=now_utc,
                heartbeat_at=now_utc,
                lease_timeout_seconds=lease_timeout_seconds,
            )
        )
        result: Any = await session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def heartbeat_run(
        self,
        session: AsyncSession,
        *,
        tenant_id: str | uuid.UUID,
        run_id: str | uuid.UUID,
        owner_id: str,
        now: datetime | None = None,
    ) -> bool:
        """Refresh heartbeat_at timestamp for a run actively owned by owner_id."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id
        now_utc = now or datetime.now(UTC)

        stmt = (
            sa.update(AgentRun)
            .where(
                AgentRun.id == r_id,
                AgentRun.tenant_id == t_id,
                AgentRun.owner_id == owner_id,
                AgentRun.status == "running",
            )
            .values(heartbeat_at=now_utc)
        )
        result: Any = await session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def find_stale_runs(
        self,
        session: AsyncSession,
        *,
        stale_threshold: datetime,
        tenant_id: str | uuid.UUID | None = None,
        limit: int = 100,
    ) -> list[AgentRun]:
        """Find abandoned runs in RUNNING state with heartbeat older than stale_threshold."""
        stmt = sa.select(AgentRun).where(
            AgentRun.status == "running",
            sa.or_(
                AgentRun.heartbeat_at < stale_threshold,
                sa.and_(
                    AgentRun.heartbeat_at.is_(None),
                    AgentRun.created_at < stale_threshold,
                ),
            ),
        )
        if tenant_id is not None:
            t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
            stmt = stmt.where(AgentRun.tenant_id == t_id)

        stmt = stmt.order_by(AgentRun.heartbeat_at.asc().nulls_first()).limit(limit)
        res = await session.execute(stmt)
        return list(res.scalars().all())

    async def reconcile_stale_run(
        self,
        session: AsyncSession,
        *,
        run_id: str | uuid.UUID,
        stale_threshold: datetime,
        termination_reason: str = "WORKER_LOST",
        tenant_id: str | uuid.UUID | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Atomically transition an abandoned RUNNING run to FAILED."""
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id
        now_utc = now or datetime.now(UTC)

        stmt = (
            sa.update(AgentRun)
            .where(
                AgentRun.id == r_id,
                AgentRun.status == "running",
                sa.or_(
                    AgentRun.heartbeat_at < stale_threshold,
                    sa.and_(
                        AgentRun.heartbeat_at.is_(None),
                        AgentRun.created_at < stale_threshold,
                    ),
                ),
            )
            .values(
                status="failed",
                termination_reason=termination_reason,
                completed_at=now_utc,
            )
        )
        if tenant_id is not None:
            t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
            stmt = stmt.where(AgentRun.tenant_id == t_id)

        result: Any = await session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def append_step(
        self,
        session: AsyncSession,
        *,
        step_id: str | uuid.UUID | None = None,
        run_id: str | uuid.UUID,
        tenant_id: str | uuid.UUID,
        sequence_number: int,
        iteration: int,
        step_type: str,
        from_state: str | None = None,
        to_state: str | None = None,
        tool_call_id: str | None = None,
        tool_name: str | None = None,
        status: str | None = None,
        latency_ms: int | None = None,
        error_type: str | None = None,
        args_hash: str | None = None,
        result_truncated: bool | None = None,
        tokens_used: int | None = None,
    ) -> AgentStep:
        """Insert a sanitized agent step record."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id
        s_id = (
            uuid.UUID(str(step_id))
            if step_id
            else (uuid.uuid4() if isinstance(step_id, str) else uuid.uuid4())
        )

        step = AgentStep(
            id=s_id,
            run_id=r_id,
            tenant_id=t_id,
            sequence_number=sequence_number,
            iteration=iteration,
            step_type=step_type,
            from_state=from_state,
            to_state=to_state,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            status=status,
            latency_ms=latency_ms,
            error_type=error_type,
            args_hash=args_hash,
            result_truncated=result_truncated,
            tokens_used=tokens_used,
        )
        session.add(step)
        await session.flush()
        return step

    async def append_tool_execution(
        self,
        session: AsyncSession,
        *,
        execution_id: str | uuid.UUID | None = None,
        run_id: str | uuid.UUID,
        tenant_id: str | uuid.UUID,
        step_id: str | uuid.UUID | None = None,
        tool_call_id: str,
        tool_name: str,
        tool_version: str = "1.0.0",
        risk_level: str,
        status: str,
        latency_ms: int = 0,
        args_hash: str | None = None,
        result_truncated: bool = False,
        original_result_characters: int | None = None,
        returned_result_characters: int | None = None,
        error_type: str | None = None,
    ) -> ToolExecution:
        """Insert a granular tool execution audit record."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id
        st_id = uuid.UUID(str(step_id)) if step_id else None
        e_id = (
            uuid.UUID(str(execution_id))
            if execution_id
            else (uuid.uuid4() if isinstance(execution_id, str) else uuid.uuid4())
        )

        record = ToolExecution(
            id=e_id,
            run_id=r_id,
            tenant_id=t_id,
            step_id=st_id,
            tool_call_id=tool_call_id,
            tool_name=tool_name,
            tool_version=tool_version,
            risk_level=risk_level,
            status=status,
            latency_ms=latency_ms,
            args_hash=args_hash,
            result_truncated=result_truncated,
            original_result_characters=original_result_characters,
            returned_result_characters=returned_result_characters,
            error_type=error_type,
        )
        session.add(record)
        await session.flush()
        return record

    async def list_runs(
        self,
        session: AsyncSession,
        *,
        tenant_id: str | uuid.UUID,
        limit: int = 50,
        offset: int = 0,
        status: str | None = None,
    ) -> list[AgentRun]:
        """List runs belonging to a tenant ordered descending by creation date."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id

        stmt = sa.select(AgentRun).where(AgentRun.tenant_id == t_id)
        if status:
            stmt = stmt.where(AgentRun.status == status)
        stmt = stmt.order_by(AgentRun.created_at.desc()).limit(limit).offset(offset)
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def get_steps(
        self,
        session: AsyncSession,
        *,
        tenant_id: str | uuid.UUID,
        run_id: str | uuid.UUID,
    ) -> list[AgentStep]:
        """Get all step records for a run under tenant isolation."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id

        stmt = (
            sa.select(AgentStep)
            .where(AgentStep.tenant_id == t_id, AgentStep.run_id == r_id)
            .order_by(AgentStep.sequence_number.asc())
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def get_tool_executions(
        self,
        session: AsyncSession,
        *,
        tenant_id: str | uuid.UUID,
        run_id: str | uuid.UUID,
    ) -> list[ToolExecution]:
        """Get all tool execution audit records for a run under tenant isolation."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        r_id = uuid.UUID(str(run_id)) if isinstance(run_id, str) else run_id

        stmt = (
            sa.select(ToolExecution)
            .where(ToolExecution.tenant_id == t_id, ToolExecution.run_id == r_id)
            .order_by(ToolExecution.created_at.asc())
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())
