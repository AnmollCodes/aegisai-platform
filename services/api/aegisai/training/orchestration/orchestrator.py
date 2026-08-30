"""
AegisAI — Phase 8.6 Default Training Orchestrator

Implements the thin coordination layer for TrainingOps integration, orchestrating
the complete lifecycle from submission and dataset preflight through worker leasing,
subprocess execution, SafeTensors CAS publishing, candidate evaluation, and governance handoff.
"""

from __future__ import annotations

import logging
import os
import shutil
import tempfile
import uuid
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from aegisai.database.models import TrainingJob
from aegisai.training.artifacts.store import LocalFilesystemArtifactStore
from aegisai.training.datasets.repository import TrainingDatasetRepository
from aegisai.training.enums import (
    DatasetStatus,
    JobPriority,
    TrainingJobStatus,
)
from aegisai.training.errors import (
    DatasetLifecycleError,
    TrainingJobNotFoundError,
    TrainingLeaseLostError,
)
from aegisai.training.execution.capability import TrainingCapabilityResolver
from aegisai.training.execution.enums import (
    BackendStatus,
)
from aegisai.training.execution.errors import TrainingHardwareCapabilityError
from aegisai.training.execution.protocols import StepMetrics
from aegisai.training.execution.worker import TrainingWorkerExecutor
from aegisai.training.jobs.repository import TrainingJobRepository
from aegisai.training.orchestration.config import TrainingOrchestrationConfig
from aegisai.training.orchestration.contracts import (
    TrainingJobSubmissionRequest,
)
from aegisai.training.orchestration.recovery import TrainingRecoveryCoordinator
from aegisai.training.service import TrainingService

logger = logging.getLogger(__name__)


class DefaultTrainingOrchestrator:
    """Thin orchestration coordinator connecting validated TrainingOps subsystems."""

    def __init__(
        self,
        training_service: TrainingService | None = None,
        job_repo: TrainingJobRepository | None = None,
        dataset_repo: TrainingDatasetRepository | None = None,
        artifact_store: LocalFilesystemArtifactStore | None = None,
        evaluation_runner: Any | None = None,
        config: TrainingOrchestrationConfig | None = None,
    ) -> None:
        self.config = config or TrainingOrchestrationConfig()
        self.job_repo = job_repo or TrainingJobRepository()
        self.dataset_repo = dataset_repo or TrainingDatasetRepository()
        self.training_service = training_service or TrainingService(
            dataset_repo=self.dataset_repo,
            job_repo=self.job_repo,
            lease_timeout_seconds=self.config.lease_timeout_seconds,
        )
        self.artifact_store = artifact_store or LocalFilesystemArtifactStore(
            root=Path(self.config.staging_base_dir) / "artifacts"
        )
        self.evaluation_runner = evaluation_runner
        self.recovery_coordinator = TrainingRecoveryCoordinator(
            training_service=self.training_service,
            artifact_store=self.artifact_store,
            config=self.config,
        )

    # ─── 1. JOB SUBMISSION & IDEMPOTENCY ─────────────────────────────────────

    async def submit_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID,
        request: TrainingJobSubmissionRequest,
        created_by: str = "system",
    ) -> TrainingJob:
        """
        Submits and enqueues a new training job.
        Verifies that the target dataset version is APPROVED and immutable.
        Enforces tenant-scoped idempotency at the database layer.
        """
        # 1. Dataset verification (Must be APPROVED)
        ds_ver = await self.dataset_repo.get_version(
            session,
            tenant_id=tenant_id,
            dataset_id=request.dataset_id,
            version=request.dataset_version,
        )
        if ds_ver is None:
            raise DatasetLifecycleError(
                f"Dataset version '{request.dataset_id}:{request.dataset_version}' "
                "not found for tenant."
            )
        if ds_ver.status != DatasetStatus.APPROVED.value:
            raise DatasetLifecycleError(
                f"Dataset version '{request.dataset_id}:{request.dataset_version}' "
                f"has status '{ds_ver.status}'. "
                "Only APPROVED dataset versions can be trained on."
            )

        # 2. Derive job ID
        job_id = f"job_lora_{uuid.uuid4().hex[:12]}"

        # Convert priority to int for TrainingService
        p_val: int = 100
        if isinstance(request.priority, int):
            p_val = request.priority
        elif isinstance(request.priority, JobPriority):
            p_map = {
                JobPriority.LOW: 100,
                JobPriority.NORMAL: 200,
                JobPriority.HIGH: 300,
                JobPriority.URGENT: 400,
            }
            p_val = p_map.get(request.priority, 100)

        # 3. Submit via authoritative TrainingService (which computes config & idempotency hashes)
        return await self.training_service.submit_training_job(
            session,
            tenant_id=tenant_id,
            job_id=job_id,
            dataset_id=request.dataset_id,
            dataset_version=request.dataset_version,
            base_model_id=request.base_model_id,
            target_model_name=request.target_model_name,
            hyperparameters=request.hyperparameters,
            baseline_model_id=request.baseline_model_id,
            priority=p_val,
            requested_runtime_profile=request.requested_runtime_profile,
            reproducibility_level=request.reproducibility_level,
            runtime_commit_sha=request.runtime_commit_sha,
            idempotency_key=request.idempotency_key,
            created_by=created_by,
        )

    # ─── 2. WORKER CLAIM & LIFECYCLE EXECUTION ───────────────────────────────

    async def process_next_job(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        *,
        worker_id: str,
        allocated_gpu_index: int | None = None,
        telemetry_sink: Callable[[StepMetrics], Any] | None = None,
    ) -> TrainingJob | None:
        """
        Claims the earliest QUEUED job using FOR UPDATE SKIP LOCKED and executes
        the complete orchestration pipeline outside long-lived DB transactions.
        """
        # Step 1: Claim next job atomically (Short TX)
        claimed_job: TrainingJob | None = None
        async with session_factory() as session:
            claimed_job = await self.job_repo.claim_job_for_worker(
                session,
                worker_id=worker_id,
                worker_pid=os.getpid(),
                allocated_gpu_index=allocated_gpu_index,
            )

        if claimed_job is None:
            return None

        # Step 2: Orchestrate execution lifecycle with fenced error boundaries
        return await self._orchestrate_claimed_job(
            session_factory,
            claimed_job,
            worker_id=worker_id,
            telemetry_sink=telemetry_sink,
        )

    async def _orchestrate_claimed_job(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        job: TrainingJob,
        *,
        worker_id: str,
        telemetry_sink: Callable[[StepMetrics], Any] | None = None,
    ) -> TrainingJob:
        """Coordinates preflight, capability check, worker execution, SafeTensors publication,
        and evaluation."""
        assert job.lease_token is not None
        assert job.lease_epoch is not None

        lease_token: uuid.UUID = job.lease_token
        lease_epoch: int = job.lease_epoch
        staging_dir = tempfile.mkdtemp(
            prefix=f"stage_{job.job_id}_",
            dir=self.config.staging_base_dir
            if Path(self.config.staging_base_dir).exists()
            else None,
        )

        try:
            # 1. Dataset Materialization & Preflight Verification
            async with session_factory() as session:
                ds_ver = await self.dataset_repo.get_version(
                    session,
                    tenant_id=job.tenant_id,
                    dataset_id=job.dataset_id,
                    version=job.dataset_version,
                )
            if ds_ver is None or ds_ver.status != DatasetStatus.APPROVED.value:
                raise DatasetLifecycleError("Dataset version is not APPROVED or has been removed.")

            dataset_path = ds_ver.storage_uri
            dataset_sha256 = ds_ver.materialization_sha256

            # 2. Hardware Capability Resolution (Zero Silent Downgrade)
            cap_report = TrainingCapabilityResolver.detect_capabilities()
            if cap_report.status == BackendStatus.BLOCKED:
                raise TrainingHardwareCapabilityError(
                    f"Host capability blocked: {cap_report.rejection_reason}"
                )

            # 3. Instantiate Worker Executor and Execute Subprocess
            executor = TrainingWorkerExecutor(
                job_repo=self.job_repo,
                artifact_store=self.artifact_store,
                evaluation_runner=self.evaluation_runner,
                heartbeat_interval_seconds=self.config.heartbeat_interval_seconds,
            )

            return await executor.execute_job(
                session_factory,
                job,
                dataset_path=dataset_path,
                dataset_sha256=dataset_sha256,
                staging_dir=staging_dir,
                telemetry_sink=telemetry_sink,
            )

        except TrainingLeaseLostError:
            logger.error(
                "Worker %s lost lease on job %s during orchestration.", worker_id, job.job_id
            )
            raise

        except Exception as exc:
            logger.exception("Orchestration failure on job %s: %s", job.job_id, exc)
            # Attempt to record failure under fence if lease is still owned
            with _SuppressAll():
                async with session_factory() as session:
                    await self.job_repo.fenced_update_job(
                        session,
                        job_id=job.job_id,
                        worker_id=worker_id,
                        lease_token=lease_token,
                        lease_epoch=lease_epoch,
                        target_status=TrainingJobStatus.FAILED,
                        error_code=exc.__class__.__name__,
                        error_message=str(exc)[:300],
                        event_type="JOB_FAILED",
                        event_message=f"Orchestration failure: {str(exc)[:200]}",
                    )
            raise

        finally:
            # Clean up local scratch staging directory
            if os.path.exists(staging_dir):
                shutil.rmtree(staging_dir, ignore_errors=True)

    # ─── 3. CANCELLATION ─────────────────────────────────────────────────────

    async def cancel_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID,
        job_id: str,
        reason: str,
    ) -> bool:
        """
        Requests cooperative cancellation of a training job.
        If the job is QUEUED, cancels it immediately.
        If VALIDATING, RUNNING, or EVALUATING, sets cancellation flag in metadata.
        Terminal states (COMPLETED, FAILED, CANCELLED, LIMIT_EXCEEDED) reject cancellation.
        """
        job = await self.job_repo.get_job(session, tenant_id=tenant_id, job_id=job_id)
        if job is None:
            raise TrainingJobNotFoundError(f"Training job '{job_id}' not found for tenant.")

        if job.status in (
            TrainingJobStatus.COMPLETED.value,
            TrainingJobStatus.FAILED.value,
            TrainingJobStatus.CANCELLED.value,
            TrainingJobStatus.LIMIT_EXCEEDED.value,
        ):
            return False

        if job.status == TrainingJobStatus.QUEUED.value:
            # Cancel immediately while queued
            job.status = TrainingJobStatus.CANCELLED.value
            job.error_code = "USER_CANCELLED"
            job.error_message = reason
            job.completed_at = datetime.now(UTC)
            await session.flush()
            await self.job_repo.record_job_event(
                session,
                tenant_id=tenant_id,
                job_id=job_id,
                event_type="JOB_CANCELLED",
                from_status=TrainingJobStatus.QUEUED.value,
                to_status=TrainingJobStatus.CANCELLED.value,
                message=f"Job cancelled while QUEUED: {reason}",
            )
            return True

        # For active running jobs, record cancellation event and metadata flag
        meta = dict(job.safe_failure_metadata or {})
        meta["cancellation_requested"] = True
        meta["cancellation_reason"] = reason
        job.safe_failure_metadata = meta
        await session.flush()
        await self.job_repo.record_job_event(
            session,
            tenant_id=tenant_id,
            job_id=job_id,
            event_type="CANCELLATION_REQUESTED",
            from_status=job.status,
            to_status=job.status,
            message=f"Cancellation requested for active job: {reason}",
        )
        return True

    # ─── 4. RECONCILIATION & ZOMBIE REAPING ───────────────────────────────────

    async def reconcile_stale_leases(
        self,
        session: AsyncSession,
        *,
        now: datetime | None = None,
    ) -> int:
        """Runs the zombie reaper sweep using configuration-driven lease timeouts."""
        result = await self.recovery_coordinator.run_reconciliation_sweep(session, now=now)
        return result.get("reconciled_jobs", 0)


class _SuppressAll:
    """Context manager to suppress all exceptions during cleanup."""

    def __enter__(self) -> None:
        pass

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> bool:
        return True
