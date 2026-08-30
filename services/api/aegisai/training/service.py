"""
AegisAI — Phase 8.3 TrainingOps Control Plane Service Layer

Coordinates dataset validation, immutable version persistence, training job lifecycle,
worker lease acquisition, universal fencing, and stale job reconciliation.
"""

from __future__ import annotations

import tempfile
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import IO, Any

from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.config import get_settings
from aegisai.database.models import (
    TrainingDatasetVersion,
    TrainingJob,
)
from aegisai.training.artifacts.repository import ArtifactRepository, CheckpointRow
from aegisai.training.artifacts.store import (
    LocalFilesystemArtifactStore,
    TrainingArtifactStore,
)
from aegisai.training.contracts import (
    DatasetValidationResult,
    TrainingHyperparameters,
)
from aegisai.training.datasets.config import DatasetIngestionConfig
from aegisai.training.datasets.repository import TrainingDatasetRepository
from aegisai.training.datasets.validator import DatasetValidator
from aegisai.training.enums import (
    CheckpointStatus,
    DatasetStatus,
    ReproducibilityLevel,
    TrainingJobStatus,
)
from aegisai.training.errors import (
    ArtifactNotFoundError,
    DatasetImmutableError,
    DatasetLifecycleError,
)
from aegisai.training.jobs.fingerprint import (
    compute_configuration_checksum,
    compute_job_idempotency_hash,
)
from aegisai.training.jobs.repository import TrainingJobRepository


class TrainingService:
    """Orchestration service for TrainingOps dataset, job, and artifact persistence."""

    def __init__(
        self,
        dataset_repo: TrainingDatasetRepository | None = None,
        job_repo: TrainingJobRepository | None = None,
        artifact_repo: ArtifactRepository | None = None,
        artifact_store: TrainingArtifactStore | None = None,
        validator: DatasetValidator | None = None,
        lease_timeout_seconds: int = 300,
    ) -> None:
        self.dataset_repo = dataset_repo or TrainingDatasetRepository()
        self.job_repo = job_repo or TrainingJobRepository()
        self.artifact_repo = artifact_repo or ArtifactRepository()
        self.artifact_store = artifact_store
        self.validator = validator or DatasetValidator()
        self.lease_timeout_seconds = lease_timeout_seconds

    # ─── DATASET MANAGEMENT ───────────────────────────────────────────────────

    async def submit_and_validate_dataset(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
        stream: IO[bytes] | bytes | str,
        storage_uri: str,
        name: str = "",
        description: str = "",
        created_by: str = "system",
        config: DatasetIngestionConfig | None = None,
        raise_on_validation_error: bool = False,
    ) -> tuple[DatasetValidationResult, TrainingDatasetVersion]:
        """
        Validates an incoming dataset stream and persists the parent dataset
        and immutable version manifest into PostgreSQL.
        """
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id

        # 1. Run full Phase 8.2 validation pipeline
        val = DatasetValidator(config=config) if config else self.validator
        val_result, val_record = val.validate_stream(
            stream,
            dataset_id=dataset_id,
            version=version,
            tenant_id=t_id,
            storage_uri=storage_uri,
            raise_on_error=raise_on_validation_error,
        )

        # 2. Ensure parent dataset exists for tenant
        existing_parent = await self.dataset_repo.get_dataset(
            session, tenant_id=t_id, dataset_id=dataset_id
        )
        if existing_parent is None:
            await self.dataset_repo.create_dataset(
                session,
                tenant_id=t_id,
                dataset_id=dataset_id,
                name=name or dataset_id,
                description=description,
                created_by=created_by,
            )

        # 3. Check for existing version
        existing_version = await self.dataset_repo.get_version(
            session, tenant_id=t_id, dataset_id=dataset_id, version=version
        )
        if existing_version is not None:
            if existing_version.status == DatasetStatus.APPROVED.value:
                raise DatasetImmutableError(
                    f"Dataset version '{dataset_id}:{version}' is already approved and immutable."
                )
            raise DatasetLifecycleError(
                f"Dataset version '{dataset_id}:{version}' already exists in status "
                f"'{existing_version.status}'."
            )

        # 4. Persist validated dataset version
        version_status = DatasetStatus.APPROVED if val_result.is_valid else DatasetStatus.REJECTED
        stats = val_result.statistics
        version_rec = await self.dataset_repo.create_version(
            session,
            tenant_id=t_id,
            dataset_id=dataset_id,
            version=version,
            format="chat_messages",
            content_identity_sha256=val_result.content_identity_sha256 or "",
            materialization_sha256=val_result.materialization_sha256 or "",
            manifest_sha256=val_result.manifest_sha256 or "",
            sample_count=stats.total_samples if stats else 0,
            train_count=stats.train_count if stats else 0,
            validation_count=stats.validation_count if stats else 0,
            test_count=stats.test_count if stats else 0,
            storage_uri=storage_uri,
            status=version_status,
            normalization_version="v1.0.0",
            validator_version="v1.0.0",
            dlp_policy_version="v1.0.0",
            contamination_policy_version="v1.0.0",
            validation_summary=val_result.model_dump(mode="json"),
        )

        return val_result, version_rec

    async def approve_dataset_version(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
    ) -> TrainingDatasetVersion:
        """Approves a dataset version, making it permanently immutable."""
        return await self.dataset_repo.approve_version(
            session, tenant_id=tenant_id, dataset_id=dataset_id, version=version
        )

    # ─── TRAINING JOB MANAGEMENT ──────────────────────────────────────────────

    async def submit_training_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
        dataset_id: str,
        dataset_version: str,
        base_model_id: str,
        target_model_name: str,
        hyperparameters: TrainingHyperparameters | dict[str, Any],
        baseline_model_id: str | None = None,
        priority: int = 100,
        requested_runtime_profile: str = "gpu_standard",
        reproducibility_level: ReproducibilityLevel = (
            ReproducibilityLevel.CONFIGURATION_REPRODUCIBLE
        ),
        runtime_commit_sha: str = "",
        idempotency_key: str | None = None,
        created_by: str = "system",
    ) -> TrainingJob:
        """
        Submits and persists a new training job into PostgreSQL.
        Verifies that the target dataset version is APPROVED and immutable.
        Enforces tenant-scoped idempotency.
        """
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id

        # 1. Verify dataset version is APPROVED
        ds_ver = await self.dataset_repo.get_version(
            session, tenant_id=t_id, dataset_id=dataset_id, version=dataset_version
        )
        if ds_ver is None:
            raise DatasetLifecycleError(
                f"Dataset version '{dataset_id}:{dataset_version}' not found for tenant."
            )
        if ds_ver.status != DatasetStatus.APPROVED.value:
            raise DatasetLifecycleError(
                f"Dataset version '{dataset_id}:{dataset_version}' has status '{ds_ver.status}'. "
                f"Only APPROVED dataset versions can be trained on."
            )

        # 2. Compute canonical configuration checksum
        hp_obj = (
            hyperparameters
            if isinstance(hyperparameters, TrainingHyperparameters)
            else TrainingHyperparameters(**hyperparameters)
        )
        config_checksum = compute_configuration_checksum(
            dataset_materialization_sha256=ds_ver.materialization_sha256,
            base_model_id=base_model_id,
            tokenizer_id=base_model_id,
            hyperparameters=hp_obj,
            reproducibility_level=reproducibility_level,
            runtime_commit_sha=runtime_commit_sha,
        )

        # 3. Compute database idempotency hash
        job_idempotency_hash = compute_job_idempotency_hash(
            tenant_id=t_id,
            configuration_checksum=config_checksum,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            idempotency_key=idempotency_key,
        )

        # 4. Insert or retrieve idempotent job
        return await self.job_repo.create_job(
            session,
            job_id=job_id,
            tenant_id=t_id,
            job_idempotency_hash=job_idempotency_hash,
            dataset_id=dataset_id,
            dataset_version=dataset_version,
            base_model_id=base_model_id,
            target_model_name=target_model_name,
            baseline_model_id=baseline_model_id,
            configuration_checksum=config_checksum,
            hyperparameters=hp_obj,
            priority=priority,
            requested_runtime_profile=requested_runtime_profile,
            reproducibility_level=reproducibility_level,
            runtime_commit_sha=runtime_commit_sha,
            created_by=created_by,
        )

    async def get_training_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
    ) -> TrainingJob | None:
        """Retrieves a single training job scoped to the authenticated tenant."""
        return await self.job_repo.get_job(session, tenant_id=tenant_id, job_id=job_id)

    async def list_training_jobs(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        status: TrainingJobStatus | str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrainingJob]:
        """Lists training jobs scoped to the authenticated tenant with pagination."""
        return await self.job_repo.list_jobs(
            session,
            tenant_id=tenant_id,
            status=status,
            limit=limit,
            offset=offset,
        )

    async def cancel_training_job(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
        reason: str = "User requested cancellation.",
    ) -> TrainingJob:
        """Cancels a queued or active training job scoped to the tenant."""
        return await self.job_repo.cancel_job(
            session,
            tenant_id=tenant_id,
            job_id=job_id,
            reason=reason,
        )

    async def claim_training_job(
        self,
        session: AsyncSession,
        *,
        worker_id: str,
        worker_pid: int | None = None,
        allocated_gpu_index: int | None = None,
        tenant_id: uuid.UUID | str | None = None,
    ) -> TrainingJob | None:
        """Atomically claims the next eligible QUEUED job for worker execution."""
        return await self.job_repo.claim_job_for_worker(
            session,
            worker_id=worker_id,
            worker_pid=worker_pid,
            allocated_gpu_index=allocated_gpu_index,
            tenant_id=tenant_id,
        )

    async def heartbeat(
        self,
        session: AsyncSession,
        *,
        job_id: str,
        worker_id: str,
        lease_token: uuid.UUID | str,
        lease_epoch: int,
    ) -> bool:
        """Sends a fenced worker heartbeat renewing lease_renewed_at."""
        return await self.job_repo.heartbeat_job(
            session,
            job_id=job_id,
            worker_id=worker_id,
            lease_token=lease_token,
            lease_epoch=lease_epoch,
        )

    async def fenced_transition(
        self,
        session: AsyncSession,
        *,
        job_id: str,
        worker_id: str,
        lease_token: uuid.UUID | str,
        lease_epoch: int,
        target_status: TrainingJobStatus | str,
        error_code: str | None = None,
        error_message: str | None = None,
        safe_failure_metadata: dict[str, Any] | None = None,
        cost_usd: float | None = None,
        duration_seconds: int | None = None,
        event_message: str = "",
    ) -> TrainingJob:
        """Executes an authoritative fenced state transition."""
        return await self.job_repo.fenced_update_job(
            session,
            job_id=job_id,
            worker_id=worker_id,
            lease_token=lease_token,
            lease_epoch=lease_epoch,
            target_status=target_status,
            error_code=error_code,
            error_message=error_message,
            safe_failure_metadata=safe_failure_metadata,
            cost_usd=cost_usd,
            duration_seconds=duration_seconds,
            event_type=f"STATUS_TRANSITION_TO_{target_status}",
            event_message=event_message,
        )

    async def reconcile_stale_jobs(
        self,
        session: AsyncSession,
        *,
        now: datetime | None = None,
    ) -> int:
        """
        Finds and transitions all abandoned jobs whose worker heartbeats have expired to FAILED.
        Returns the number of successfully reconciled jobs.
        """
        now_utc = now or datetime.now(UTC)
        stale_threshold = now_utc - timedelta(seconds=self.lease_timeout_seconds)

        stale_jobs = await self.job_repo.find_stale_jobs(session, stale_threshold=stale_threshold)
        reconciled_count = 0
        for job in stale_jobs:
            success = await self.job_repo.reconcile_stale_job(
                session,
                job_id=job.job_id,
                stale_threshold=stale_threshold,
                error_code="WORKER_LOST",
                error_message=(f"Worker lease expired (timeout: {self.lease_timeout_seconds}s)."),
                now=now_utc,
            )
            if success:
                reconciled_count += 1

        return reconciled_count

    async def execute_claimed_job(
        self,
        session_factory: Any,
        job: TrainingJob,
        *,
        artifact_store: Any,
        dataset_path: str,
        dataset_sha256: str,
        staging_dir: str,
        evaluation_runner: Any | None = None,
        telemetry_sink: Any | None = None,
    ) -> TrainingJob:
        """Executes a claimed training job through the TrainingWorkerExecutor."""
        from aegisai.training.execution.worker import TrainingWorkerExecutor

        executor = TrainingWorkerExecutor(
            job_repo=self.job_repo,
            artifact_store=artifact_store,
            evaluation_runner=evaluation_runner,
            heartbeat_interval_seconds=max(5.0, self.lease_timeout_seconds / 4.0),
        )
        return await executor.execute_job(
            session_factory,
            job,
            dataset_path=dataset_path,
            dataset_sha256=dataset_sha256,
            staging_dir=staging_dir,
            telemetry_sink=telemetry_sink,
        )

    # ─── CHECKPOINT & ARTIFACT MANAGEMENT (PHASE 8.7.3) ───────────────────────

    async def list_job_checkpoints(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        job_id: str,
        limit: int = 50,
        offset: int = 0,
    ) -> tuple[list[CheckpointRow], int]:
        """List checkpoints for a training job, validating tenant job ownership."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        job = await self.job_repo.get_job(session, tenant_id=t_id, job_id=job_id)
        if job is None:
            raise ArtifactNotFoundError(f"Training job '{job_id}' not found.")

        checkpoints = await self.artifact_repo.list_checkpoints(
            session, tenant_id=t_id, job_id=job_id
        )
        total = len(checkpoints)
        return checkpoints[offset : offset + limit], total

    async def get_checkpoint_detail(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        checkpoint_id: str,
    ) -> tuple[CheckpointRow, list[dict[str, Any]]] | None:
        """Retrieve checkpoint details and associated artifact files for a tenant."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        checkpoint = await self.artifact_repo.get_checkpoint(
            session, tenant_id=t_id, checkpoint_id=checkpoint_id
        )
        if checkpoint is None:
            return None

        files = await self.artifact_repo.list_files_for_checkpoint(
            session, tenant_id=t_id, checkpoint_id=checkpoint_id
        )
        return checkpoint, files

    async def verify_checkpoint(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        checkpoint_id: str,
        artifact_store: TrainingArtifactStore | None = None,
        now: datetime | None = None,
    ) -> CheckpointRow:
        """Trigger cryptographic SHA-256 CAS verification for a checkpoint."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        checkpoint = await self.artifact_repo.get_checkpoint(
            session, tenant_id=t_id, checkpoint_id=checkpoint_id
        )
        if checkpoint is None:
            raise ArtifactNotFoundError(f"Checkpoint '{checkpoint_id}' not found.")

        store = artifact_store or self.artifact_store
        if store is None:
            settings = get_settings()
            artifact_root = getattr(
                settings,
                "training_artifact_dir",
                str(Path(tempfile.gettempdir()) / "aegisai_artifacts"),
            )
            store = LocalFilesystemArtifactStore(root=artifact_root)

        # Run authoritative Phase 8.4 artifact verification
        store.verify_artifact(checkpoint.storage_uri, checkpoint.manifest_sha256)

        now_utc = now or datetime.now(UTC)
        target_status = checkpoint.status
        if checkpoint.status in (CheckpointStatus.CREATED.value, CheckpointStatus.VALIDATING.value):
            target_status = CheckpointStatus.VERIFIED.value

        await self.artifact_repo.transition_checkpoint_status(
            session,
            checkpoint_id=checkpoint_id,
            tenant_id=t_id,
            from_status=checkpoint.status,
            to_status=target_status,
            extra_updates={"verified_at": now_utc},
        )
        updated = await self.artifact_repo.get_checkpoint(
            session, tenant_id=t_id, checkpoint_id=checkpoint_id
        )
        if updated is None:
            raise ArtifactNotFoundError(f"Checkpoint '{checkpoint_id}' not found.")
        return updated
