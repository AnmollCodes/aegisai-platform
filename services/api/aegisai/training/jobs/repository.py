"""
AegisAI — Phase 8.3 TrainingOps Job PostgreSQL Repository

Provides strictly tenant-scoped data access, worker lease management,
universal fencing enforcement, idempotency, and stale worker reconciliation for:
- llmops.training_jobs (authoritative training job lifecycle & lease state)
- llmops.training_job_events (immutable audit log of job lifecycle events)
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import TrainingJob, TrainingJobEvent
from aegisai.training.contracts import TrainingHyperparameters
from aegisai.training.enums import (
    CostStatus,
    ReproducibilityLevel,
    TrainingJobStatus,
)
from aegisai.training.errors import (
    TrainingIdempotencyConflictError,
    TrainingLeaseLostError,
    TrainingStateTransitionError,
)

ACTIVE_JOB_STATUSES = (
    TrainingJobStatus.QUEUED.value,
    TrainingJobStatus.VALIDATING.value,
    TrainingJobStatus.RUNNING.value,
    TrainingJobStatus.EVALUATING.value,
)

TERMINAL_JOB_STATUSES = (
    TrainingJobStatus.COMPLETED.value,
    TrainingJobStatus.FAILED.value,
    TrainingJobStatus.CANCELLED.value,
    TrainingJobStatus.LIMIT_EXCEEDED.value,
)


class TrainingJobRepository:
    """PostgreSQL repository for TrainingOps jobs, leases, and universal worker fencing."""

    async def create_job(
        self,
        session: AsyncSession,
        *,
        job_id: str,
        tenant_id: uuid.UUID | str,
        job_idempotency_hash: str,
        dataset_id: str,
        dataset_version: str,
        base_model_id: str,
        target_model_name: str,
        configuration_checksum: str,
        hyperparameters: TrainingHyperparameters | dict[str, Any],
        baseline_model_id: str | None = None,
        priority: int = 100,
        requested_runtime_profile: str = "gpu_standard",
        reproducibility_level: ReproducibilityLevel | str = (
            ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE
        ),
        runtime_commit_sha: str = "",
        created_by: str = "system",
        created_at: datetime | None = None,
    ) -> TrainingJob:
        """
        Creates a new TrainingJob in QUEUED state.
        Enforces tenant-scoped idempotency at the database layer.
        """
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        now_utc = created_at or datetime.now(UTC)

        # 1. Check for an active job with the same idempotency hash
        existing_active = await self.get_active_job_by_idempotency_hash(
            session, tenant_id=t_id, job_idempotency_hash=job_idempotency_hash
        )
        if existing_active is not None:
            if existing_active.configuration_checksum == configuration_checksum:
                return existing_active
            raise TrainingIdempotencyConflictError(
                f"Active job '{existing_active.job_id}' already exists with matching "
                f"idempotency key but conflicting configuration."
            )

        hp_dict = (
            hyperparameters.model_dump(mode="json")
            if isinstance(hyperparameters, TrainingHyperparameters)
            else hyperparameters
        )
        reprod_val = (
            reproducibility_level.value
            if isinstance(reproducibility_level, ReproducibilityLevel)
            else str(reproducibility_level)
        )

        job = TrainingJob(
            job_id=job_id,
            tenant_id=t_id,
            job_idempotency_hash=job_idempotency_hash,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            base_model_id=base_model_id,
            target_model_name=target_model_name,
            baseline_model_id=baseline_model_id,
            configuration_checksum=configuration_checksum,
            hyperparameters=hp_dict,
            status=TrainingJobStatus.QUEUED.value,
            priority=priority,
            requested_runtime_profile=requested_runtime_profile,
            reproducibility_level=reprod_val,
            runtime_commit_sha=runtime_commit_sha,
            created_by=created_by,
            created_at=now_utc,
            lease_epoch=0,
            cost_status=CostStatus.UNPRICED.value,
            safe_failure_metadata={},
        )
        session.add(job)
        await session.flush()

        await self.record_job_event(
            session,
            tenant_id=t_id,
            job_id=job_id,
            event_type="JOB_CREATED",
            to_status=TrainingJobStatus.QUEUED.value,
            message="Training job submitted and queued.",
            now=now_utc,
        )

        return job

    async def get_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
    ) -> TrainingJob | None:
        """Retrieves a training job strictly filtered by tenant_id and job_id."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        stmt = sa.select(TrainingJob).where(
            TrainingJob.job_id == job_id,
            TrainingJob.tenant_id == t_id,
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_active_job_by_idempotency_hash(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        job_idempotency_hash: str,
    ) -> TrainingJob | None:
        """Finds any non-terminal training job for the tenant matching the idempotency hash."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        stmt = sa.select(TrainingJob).where(
            TrainingJob.tenant_id == t_id,
            TrainingJob.job_idempotency_hash == job_idempotency_hash,
            TrainingJob.status.in_(ACTIVE_JOB_STATUSES),
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_jobs(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        status: TrainingJobStatus | str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrainingJob]:
        """Lists training jobs strictly scoped to tenant_id."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        stmt = sa.select(TrainingJob).where(TrainingJob.tenant_id == t_id)
        if status:
            status_val = status.value if isinstance(status, TrainingJobStatus) else str(status)
            stmt = stmt.where(TrainingJob.status == status_val)
        stmt = stmt.order_by(TrainingJob.created_at.desc()).limit(limit).offset(offset)
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def claim_job_for_worker(
        self,
        session: AsyncSession,
        *,
        worker_id: str,
        worker_pid: int | None = None,
        allocated_gpu_index: int | None = None,
        tenant_id: uuid.UUID | str | None = None,
        now: datetime | None = None,
    ) -> TrainingJob | None:
        """
        Atomically claims the earliest QUEUED training job using FOR UPDATE SKIP LOCKED.
        Increments lease_epoch and issues a new random lease_token.
        """
        now_utc = now or datetime.now(UTC)
        new_lease_token = uuid.uuid4()

        # Step 1: Lock the next eligible job atomically
        select_stmt = (
            sa.select(TrainingJob.job_id)
            .where(TrainingJob.status == TrainingJobStatus.QUEUED.value)
            .order_by(TrainingJob.priority.desc(), TrainingJob.created_at.asc())
            .limit(1)
            .with_for_update(skip_locked=True)
        )
        if tenant_id is not None:
            t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
            select_stmt = select_stmt.where(TrainingJob.tenant_id == t_id)

        claimed_id_res = await session.execute(select_stmt)
        claimed_job_id = claimed_id_res.scalar_one_or_none()
        if not claimed_job_id:
            return None

        # Step 2: Update the claimed job with new lease epoch and worker ownership
        update_stmt = (
            sa.update(TrainingJob)
            .where(
                TrainingJob.job_id == claimed_job_id,
                TrainingJob.status == TrainingJobStatus.QUEUED.value,
            )
            .values(
                status=TrainingJobStatus.VALIDATING.value,
                worker_id=worker_id,
                worker_pid=worker_pid,
                allocated_gpu_index=allocated_gpu_index,
                lease_token=new_lease_token,
                lease_epoch=TrainingJob.lease_epoch + 1,
                lease_renewed_at=now_utc,
                started_at=now_utc,
            )
            .returning(TrainingJob)
        )
        res = await session.execute(update_stmt)
        claimed_job = res.scalar_one_or_none()
        if not claimed_job:
            return None

        await self.record_job_event(
            session,
            tenant_id=claimed_job.tenant_id,
            job_id=claimed_job.job_id,
            event_type="JOB_CLAIMED",
            from_status=TrainingJobStatus.QUEUED.value,
            to_status=TrainingJobStatus.VALIDATING.value,
            worker_id=worker_id,
            lease_epoch=claimed_job.lease_epoch,
            message=f"Claimed by worker '{worker_id}' (epoch {claimed_job.lease_epoch}).",
            now=now_utc,
        )

        return claimed_job

    async def heartbeat_job(
        self,
        session: AsyncSession,
        *,
        job_id: str,
        worker_id: str,
        lease_token: uuid.UUID | str,
        lease_epoch: int,
        now: datetime | None = None,
    ) -> bool:
        """
        Universal fenced heartbeat. Updates lease_renewed_at ONLY IF
        the worker matches current worker_id, lease_token, and lease_epoch.
        Returns False if the worker has been fenced out.
        """
        token_uuid = uuid.UUID(str(lease_token)) if isinstance(lease_token, str) else lease_token
        now_utc = now or datetime.now(UTC)

        stmt = (
            sa.update(TrainingJob)
            .where(
                TrainingJob.job_id == job_id,
                TrainingJob.worker_id == worker_id,
                TrainingJob.lease_token == token_uuid,
                TrainingJob.lease_epoch == lease_epoch,
                TrainingJob.status.in_(ACTIVE_JOB_STATUSES),
            )
            .values(lease_renewed_at=now_utc)
        )
        result: Any = await session.execute(stmt)
        return bool(result.rowcount and result.rowcount > 0)

    async def fenced_update_job(
        self,
        session: AsyncSession,
        *,
        job_id: str,
        worker_id: str,
        lease_token: uuid.UUID | str,
        lease_epoch: int,
        target_status: TrainingJobStatus | str | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        safe_failure_metadata: dict[str, Any] | None = None,
        cost_usd: float | None = None,
        cost_status: CostStatus | str | None = None,
        duration_seconds: int | None = None,
        event_type: str | None = None,
        event_message: str = "",
        now: datetime | None = None,
    ) -> TrainingJob:
        """
        Universal fenced mutation. Performs updates strictly enforcing
        WHERE job_id = :id AND worker_id = :worker_id AND
        lease_token = :token AND lease_epoch = :epoch.
        If rowcount == 0, raises TrainingLeaseLostError.
        """
        token_uuid = uuid.UUID(str(lease_token)) if isinstance(lease_token, str) else lease_token
        now_utc = now or datetime.now(UTC)

        values: dict[str, Any] = {"lease_renewed_at": now_utc}
        if target_status is not None:
            status_val = (
                target_status.value
                if isinstance(target_status, TrainingJobStatus)
                else str(target_status)
            )
            values["status"] = status_val
            if status_val in TERMINAL_JOB_STATUSES:
                values["completed_at"] = now_utc

        if error_code is not None:
            values["error_code"] = error_code
        if error_message is not None:
            values["error_message"] = error_message
        if safe_failure_metadata is not None:
            values["safe_failure_metadata"] = safe_failure_metadata
        if cost_usd is not None:
            values["cost_usd"] = cost_usd
        if cost_status is not None:
            values["cost_status"] = (
                cost_status.value if isinstance(cost_status, CostStatus) else str(cost_status)
            )
        if duration_seconds is not None:
            values["duration_seconds"] = duration_seconds

        stmt = (
            sa.update(TrainingJob)
            .where(
                TrainingJob.job_id == job_id,
                TrainingJob.worker_id == worker_id,
                TrainingJob.lease_token == token_uuid,
                TrainingJob.lease_epoch == lease_epoch,
                TrainingJob.status.in_(ACTIVE_JOB_STATUSES),
            )
            .values(**values)
            .returning(TrainingJob)
        )
        res = await session.execute(stmt)
        updated_job = res.scalar_one_or_none()
        if not updated_job:
            raise TrainingLeaseLostError(
                f"Worker '{worker_id}' (epoch {lease_epoch}) has lost its lease on job '{job_id}'."
            )

        if event_type is not None:
            await self.record_job_event(
                session,
                tenant_id=updated_job.tenant_id,
                job_id=job_id,
                event_type=event_type,
                to_status=values.get("status"),
                worker_id=worker_id,
                lease_epoch=lease_epoch,
                message=event_message,
                now=now_utc,
            )

        return updated_job

    async def find_stale_jobs(
        self,
        session: AsyncSession,
        *,
        stale_threshold: datetime,
        limit: int = 100,
    ) -> list[TrainingJob]:
        """Finds non-terminal jobs whose lease heartbeat has expired."""
        stmt = (
            sa.select(TrainingJob)
            .where(
                TrainingJob.status.in_(
                    [
                        TrainingJobStatus.VALIDATING.value,
                        TrainingJobStatus.RUNNING.value,
                        TrainingJobStatus.EVALUATING.value,
                    ]
                ),
                sa.or_(
                    TrainingJob.lease_renewed_at < stale_threshold,
                    sa.and_(
                        TrainingJob.lease_renewed_at.is_(None),
                        TrainingJob.created_at < stale_threshold,
                    ),
                ),
            )
            .order_by(TrainingJob.lease_renewed_at.asc().nulls_first())
            .limit(limit)
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def reconcile_stale_job(
        self,
        session: AsyncSession,
        *,
        job_id: str,
        stale_threshold: datetime,
        error_code: str = "WORKER_LOST",
        error_message: str = "Worker heartbeat expired without renewal.",
        now: datetime | None = None,
    ) -> bool:
        """
        Atomically transitions an abandoned training job to FAILED status.
        Only succeeds if the job is still abandoned.
        """
        now_utc = now or datetime.now(UTC)

        stmt = (
            sa.update(TrainingJob)
            .where(
                TrainingJob.job_id == job_id,
                TrainingJob.status.in_(
                    [
                        TrainingJobStatus.VALIDATING.value,
                        TrainingJobStatus.RUNNING.value,
                        TrainingJobStatus.EVALUATING.value,
                    ]
                ),
                sa.or_(
                    TrainingJob.lease_renewed_at < stale_threshold,
                    sa.and_(
                        TrainingJob.lease_renewed_at.is_(None),
                        TrainingJob.created_at < stale_threshold,
                    ),
                ),
            )
            .values(
                status=TrainingJobStatus.FAILED.value,
                error_code=error_code,
                error_message=error_message,
                completed_at=now_utc,
            )
            .returning(TrainingJob)
        )
        res = await session.execute(stmt)
        reconciled = res.scalar_one_or_none()
        if not reconciled:
            return False

        await self.record_job_event(
            session,
            tenant_id=reconciled.tenant_id,
            job_id=job_id,
            event_type="JOB_RECONCILED",
            from_status="STALE_RUNNING",
            to_status=TrainingJobStatus.FAILED.value,
            message=f"Job marked FAILED by reconciler ({error_code}: {error_message}).",
            now=now_utc,
        )
        return True

    async def cancel_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
        reason: str = "User requested cancellation.",
        now: datetime | None = None,
    ) -> TrainingJob:
        """Cancels a queued or running training job."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        now_utc = now or datetime.now(UTC)

        job = await self.get_job(session, tenant_id=t_id, job_id=job_id)
        if job is None:
            raise TrainingStateTransitionError(f"Job '{job_id}' not found.")

        if job.status in TERMINAL_JOB_STATUSES:
            return job

        prev_status = job.status
        job.status = TrainingJobStatus.CANCELLED.value
        job.error_code = "USER_CANCELLED"
        job.error_message = reason
        job.completed_at = now_utc
        await session.flush()

        await self.record_job_event(
            session,
            tenant_id=t_id,
            job_id=job_id,
            event_type="JOB_CANCELLED",
            from_status=prev_status,
            to_status=TrainingJobStatus.CANCELLED.value,
            message=reason,
            now=now_utc,
        )
        return job

    async def record_job_event(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
        event_type: str,
        from_status: str | None = None,
        to_status: str | None = None,
        worker_id: str | None = None,
        lease_epoch: int | None = None,
        message: str = "",
        details: dict[str, Any] | None = None,
        now: datetime | None = None,
    ) -> TrainingJobEvent:
        """Appends an immutable audit event for a training job."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        now_utc = now or datetime.now(UTC)

        event = TrainingJobEvent(
            id=uuid.uuid4(),
            job_id=job_id,
            tenant_id=t_id,
            event_type=event_type,
            from_status=from_status,
            to_status=to_status,
            worker_id=worker_id,
            lease_epoch=lease_epoch,
            message=message,
            details_json=details or {},
            created_at=now_utc,
        )
        session.add(event)
        await session.flush()
        return event

    async def list_job_events(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
        limit: int = 100,
    ) -> list[TrainingJobEvent]:
        """Lists lifecycle audit events for a job."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        stmt = (
            sa.select(TrainingJobEvent)
            .where(
                TrainingJobEvent.job_id == job_id,
                TrainingJobEvent.tenant_id == t_id,
            )
            .order_by(TrainingJobEvent.created_at.asc())
            .limit(limit)
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())
