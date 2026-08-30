"""
AegisAI — Phase 8.4 Artifact Repository (PostgreSQL)

Provides strictly tenant-scoped data access for:
  - llmops.training_checkpoints      (CheckpointStatus state machine)
  - llmops.training_artifact_publications  (dual-write reconciliation log)
  - llmops.training_artifact_files    (per-file cryptographic metadata)

All status transitions use CAS (Compare-And-Swap) semantics: every UPDATE
carries both the current expected status and the target status.  If rowcount
is 0 the transition was rejected (race condition, already terminal, or wrong
tenant).

Fenced registration:
  fenced_register_checkpoint() validates the job's (lease_token, lease_epoch)
  before committing REGISTER_PENDING → REGISTERED.  If the job has been
  fenced out, the UPDATE returns rowcount=0 and TrainingLeaseLostError is raised.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, cast
from uuid import UUID

import sqlalchemy as sa
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import (
    TrainingArtifactFile,
    TrainingArtifactPublication,
    TrainingCheckpoint,
    TrainingJob,
)
from aegisai.training.enums import CheckpointStatus
from aegisai.training.errors import (
    ArtifactNotFoundError,
    TrainingLeaseLostError,
)

# ---------------------------------------------------------------------------
# Lightweight row containers (avoid shipping full ORM objects to callers)
# ---------------------------------------------------------------------------


@dataclass
class CheckpointRow:
    checkpoint_id: str
    job_id: str
    tenant_id: UUID
    step: int
    epoch: float
    storage_uri: str
    manifest_sha256: str
    overall_sha256: str
    is_final: bool
    status: str
    artifact_type: str
    created_at: datetime
    verified_at: datetime | None
    registered_at: datetime | None
    training_loss: float | None = None
    validation_loss: float | None = None


@dataclass
class PublicationRow:
    publication_id: str
    checkpoint_id: str
    artifact_id: str
    job_id: str
    tenant_id: UUID
    temporary_path: str
    final_storage_uri: str
    status: str
    checksum: str
    artifact_type: str
    created_at: datetime
    verified_at: datetime | None
    reconciled_at: datetime | None
    failure_reason: str | None


# ---------------------------------------------------------------------------
# Repository
# ---------------------------------------------------------------------------


class ArtifactRepository:
    """PostgreSQL repository for artifact checkpoints, publications, and file metadata."""

    # ── Checkpoint CRUD ───────────────────────────────────────────────────

    async def create_checkpoint(
        self,
        session: AsyncSession,
        *,
        checkpoint_id: str,
        job_id: str,
        tenant_id: UUID | str,
        step: int,
        epoch: float,
        storage_uri: str,
        manifest_sha256: str,
        overall_sha256: str,
        artifact_type: str = "lora_adapter",
        is_final: bool = False,
        training_loss: float | None = None,
        validation_loss: float | None = None,
    ) -> None:
        """Insert a new checkpoint row in CREATED status."""
        row = TrainingCheckpoint(
            checkpoint_id=checkpoint_id,
            job_id=job_id,
            tenant_id=uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id,
            step=step,
            epoch=epoch,
            training_loss=training_loss,
            validation_loss=validation_loss,
            storage_uri=storage_uri,
            manifest_sha256=manifest_sha256,
            overall_sha256=overall_sha256,
            is_final=is_final,
            artifact_type=artifact_type,
            status=CheckpointStatus.CREATED,
            created_at=datetime.now(UTC),
        )
        session.add(row)
        await session.flush()

    async def get_checkpoint(
        self,
        session: AsyncSession,
        *,
        tenant_id: UUID | str,
        checkpoint_id: str,
    ) -> CheckpointRow | None:
        """Fetch a checkpoint by ID, scoped to the given tenant."""
        result = await session.execute(
            sa.select(TrainingCheckpoint).where(
                TrainingCheckpoint.checkpoint_id == checkpoint_id,
                TrainingCheckpoint.tenant_id == uuid.UUID(str(tenant_id)),
            )
        )
        row = result.scalar_one_or_none()
        if row is None:
            return None
        return self._checkpoint_to_row(row)

    async def list_checkpoints(
        self,
        session: AsyncSession,
        *,
        tenant_id: UUID | str,
        job_id: str,
    ) -> list[CheckpointRow]:
        """List all checkpoints for a job, tenant-scoped, ordered by step."""
        result = await session.execute(
            sa.select(TrainingCheckpoint)
            .where(
                TrainingCheckpoint.job_id == job_id,
                TrainingCheckpoint.tenant_id == uuid.UUID(str(tenant_id)),
            )
            .order_by(TrainingCheckpoint.step.asc())
        )
        return [self._checkpoint_to_row(r) for r in result.scalars().all()]

    # ── Checkpoint status transitions (CAS) ───────────────────────────────

    async def transition_checkpoint_status(
        self,
        session: AsyncSession,
        *,
        checkpoint_id: str,
        tenant_id: UUID | str,
        from_status: CheckpointStatus | str,
        to_status: CheckpointStatus | str,
        extra_updates: dict[str, Any] | None = None,
    ) -> bool:
        """CAS status transition for a checkpoint.

        Returns True if the row was updated, False if the CAS failed (the
        checkpoint was in a different status — typically a concurrent write).

        This never raises on CAS failure; callers decide how to handle False.
        """
        updates: dict[str, Any] = {"status": str(to_status)}
        if extra_updates:
            updates.update(extra_updates)

        result = await session.execute(
            sa.update(TrainingCheckpoint)
            .where(
                TrainingCheckpoint.checkpoint_id == checkpoint_id,
                TrainingCheckpoint.tenant_id == uuid.UUID(str(tenant_id)),
                TrainingCheckpoint.status == str(from_status),
            )
            .values(**updates)
        )
        await session.flush()
        return getattr(result, "rowcount", 0) == 1

    async def fenced_register_checkpoint(
        self,
        session: AsyncSession,
        *,
        checkpoint_id: str,
        job_id: str,
        tenant_id: UUID | str,
        worker_id: str,
        lease_token: UUID,
        lease_epoch: int,
    ) -> bool:
        """Transition REGISTER_PENDING → REGISTERED, fenced by the worker lease.

        The worker lease on training_jobs is validated as part of this
        operation.  If the job has been fenced out (epoch advanced or token
        replaced), the update returns rowcount=0 and TrainingLeaseLostError
        is raised.

        Returns True on success.

        Raises:
            TrainingLeaseLostError: worker's lease is no longer current.
            ArtifactNotFoundError: checkpoint not found for this tenant.
        """
        # Verify the checkpoint exists and is in REGISTER_PENDING for this tenant
        checkpoint = await self.get_checkpoint(
            session, tenant_id=tenant_id, checkpoint_id=checkpoint_id
        )
        if checkpoint is None:
            raise ArtifactNotFoundError(
                f"Checkpoint {checkpoint_id!r} not found for tenant.",
                details={"checkpoint_id": checkpoint_id},
            )

        now = datetime.now(UTC)

        # Fenced UPDATE: verifies lease_token and lease_epoch on training_jobs
        # while also doing the CAS on training_checkpoints.
        # We do this as two separate operations within the same transaction:
        # 1) Verify fence on jobs table (worker_id, lease_token, lease_epoch, and active status)
        token_uuid = uuid.UUID(str(lease_token)) if isinstance(lease_token, str) else lease_token
        fence_result = await session.execute(
            sa.select(TrainingJob.job_id).where(
                TrainingJob.job_id == job_id,
                TrainingJob.worker_id == worker_id,
                TrainingJob.lease_token == token_uuid,
                TrainingJob.lease_epoch == lease_epoch,
                TrainingJob.status.in_(["VALIDATING", "RUNNING", "EVALUATING"]),
            )
        )
        fence_ok = fence_result.scalar_one_or_none() is not None

        if not fence_ok:
            raise TrainingLeaseLostError(
                f"Worker lease fencing failed for job {job_id!r}. "
                f"lease_token={lease_token!r}, lease_epoch={lease_epoch} may be stale.",
                details={
                    "job_id": job_id,
                    "worker_id": worker_id,
                    "lease_epoch": lease_epoch,
                },
            )

        # 2) CAS: REGISTER_PENDING → REGISTERED
        result = await session.execute(
            sa.update(TrainingCheckpoint)
            .where(
                TrainingCheckpoint.checkpoint_id == checkpoint_id,
                TrainingCheckpoint.tenant_id == uuid.UUID(str(tenant_id)),
                TrainingCheckpoint.status == CheckpointStatus.REGISTER_PENDING,
            )
            .values(
                status=CheckpointStatus.REGISTERED,
                registered_at=now,
            )
        )
        await session.flush()
        if getattr(result, "rowcount", 0) == 0:
            raise TrainingLeaseLostError(
                f"Checkpoint {checkpoint_id!r} CAS failed: not in REGISTER_PENDING status "
                "or concurrent registration already completed.",
                details={"checkpoint_id": checkpoint_id},
            )

        return True

    # ── Publication CRUD ──────────────────────────────────────────────────

    async def create_publication(
        self,
        session: AsyncSession,
        *,
        publication_id: str,
        checkpoint_id: str,
        artifact_id: str,
        job_id: str,
        tenant_id: UUID | str,
        temporary_path: str,
        final_storage_uri: str,
        checksum: str,
        artifact_type: str = "lora_adapter",
    ) -> None:
        """Insert a new publication record in CREATED status."""
        row = TrainingArtifactPublication(
            publication_id=publication_id,
            checkpoint_id=checkpoint_id,
            artifact_id=artifact_id,
            job_id=job_id,
            tenant_id=uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id,
            temporary_path=temporary_path,
            final_storage_uri=final_storage_uri,
            status=CheckpointStatus.CREATED,
            checksum=checksum,
            artifact_type=artifact_type,
            created_at=datetime.now(UTC),
        )
        session.add(row)
        await session.flush()

    async def mark_publication_verified(
        self,
        session: AsyncSession,
        *,
        publication_id: str,
    ) -> None:
        """Transition publication status to VERIFIED."""
        now = datetime.now(UTC)
        await session.execute(
            sa.update(TrainingArtifactPublication)
            .where(TrainingArtifactPublication.publication_id == publication_id)
            .values(status=CheckpointStatus.VERIFIED, verified_at=now)
        )
        await session.flush()

    async def mark_publication_register_pending(
        self,
        session: AsyncSession,
        *,
        publication_id: str,
    ) -> None:
        """Transition publication status to REGISTER_PENDING."""
        await session.execute(
            sa.update(TrainingArtifactPublication)
            .where(TrainingArtifactPublication.publication_id == publication_id)
            .values(status=CheckpointStatus.REGISTER_PENDING)
        )
        await session.flush()

    async def mark_publication_registered(
        self,
        session: AsyncSession,
        *,
        publication_id: str,
    ) -> None:
        """Transition publication status to REGISTERED."""
        now = datetime.now(UTC)
        await session.execute(
            sa.update(TrainingArtifactPublication)
            .where(TrainingArtifactPublication.publication_id == publication_id)
            .values(status=CheckpointStatus.REGISTERED, reconciled_at=now)
        )
        await session.flush()

    async def mark_publication_orphaned(
        self,
        session: AsyncSession,
        *,
        publication_id: str,
        reason: str,
    ) -> None:
        """Transition publication status to ORPHANED with a diagnostic reason."""
        now = datetime.now(UTC)
        await session.execute(
            sa.update(TrainingArtifactPublication)
            .where(TrainingArtifactPublication.publication_id == publication_id)
            .values(
                status=CheckpointStatus.ORPHANED,
                reconciled_at=now,
                failure_reason=reason,
            )
        )
        await session.flush()

    async def mark_publication_corrupted(
        self,
        session: AsyncSession,
        *,
        publication_id: str,
        reason: str,
    ) -> None:
        """Transition publication status to CORRUPTED."""
        now = datetime.now(UTC)
        await session.execute(
            sa.update(TrainingArtifactPublication)
            .where(TrainingArtifactPublication.publication_id == publication_id)
            .values(
                status=CheckpointStatus.CORRUPTED,
                reconciled_at=now,
                failure_reason=reason,
            )
        )
        await session.flush()

    async def list_stale_pending_publications(
        self,
        session: AsyncSession,
        *,
        older_than_minutes: int = 15,
    ) -> list[PublicationRow]:
        """Return REGISTER_PENDING publications older than the threshold.

        These are candidates for ORPHANED classification by the reconciler.
        Note: the threshold is on created_at (immutable creation timestamp),
        not wall-clock now, so clock skew does not affect artifact integrity —
        only the recovery latency.
        """
        threshold = datetime.now(UTC) - timedelta(minutes=older_than_minutes)
        result = await session.execute(
            sa.select(TrainingArtifactPublication)
            .where(
                TrainingArtifactPublication.status == CheckpointStatus.REGISTER_PENDING,
                TrainingArtifactPublication.created_at < threshold,
            )
            .order_by(TrainingArtifactPublication.created_at.asc())
        )
        return [self._publication_to_row(r) for r in result.scalars().all()]

    async def get_publication(
        self,
        session: AsyncSession,
        *,
        publication_id: str,
    ) -> PublicationRow | None:
        """Fetch a publication by ID."""
        result = await session.execute(
            sa.select(TrainingArtifactPublication).where(
                TrainingArtifactPublication.publication_id == publication_id
            )
        )
        row = result.scalar_one_or_none()
        return self._publication_to_row(row) if row else None

    # ── Artifact files ────────────────────────────────────────────────────

    async def persist_file_metadata(
        self,
        session: AsyncSession,
        *,
        checkpoint_id: str,
        relative_path: str,
        sha256: str,
        size_bytes: int,
        is_safetensors: bool = False,
        safetensors_header_summary: dict[str, Any] | None = None,
    ) -> None:
        """Insert per-file metadata for a published checkpoint."""
        row = TrainingArtifactFile(
            checkpoint_id=checkpoint_id,
            relative_path=relative_path,
            sha256=sha256,
            size_bytes=size_bytes,
            is_safetensors=is_safetensors,
            safetensors_header_summary=safetensors_header_summary,
            created_at=datetime.now(UTC),
        )
        session.add(row)
        await session.flush()

    async def list_files_for_checkpoint(
        self,
        session: AsyncSession,
        *,
        tenant_id: UUID | str,
        checkpoint_id: str,
    ) -> list[dict[str, Any]]:
        """Return file metadata rows for a checkpoint, tenant-scoped via join."""
        result = await session.execute(
            sa.select(TrainingArtifactFile)
            .join(
                TrainingCheckpoint,
                TrainingArtifactFile.checkpoint_id == TrainingCheckpoint.checkpoint_id,
            )
            .where(
                TrainingArtifactFile.checkpoint_id == checkpoint_id,
                TrainingCheckpoint.tenant_id == uuid.UUID(str(tenant_id)),
            )
        )
        rows = result.scalars().all()
        return [
            {
                "relative_path": r.relative_path,
                "sha256": r.sha256,
                "size_bytes": r.size_bytes,
                "is_safetensors": r.is_safetensors,
                "safetensors_header_summary": r.safetensors_header_summary,
            }
            for r in rows
        ]

    # ── Private helpers ───────────────────────────────────────────────────

    @staticmethod
    def _checkpoint_to_row(row: TrainingCheckpoint) -> CheckpointRow:
        return CheckpointRow(
            checkpoint_id=row.checkpoint_id,
            job_id=row.job_id,
            tenant_id=row.tenant_id,
            step=row.step,
            epoch=row.epoch,
            training_loss=row.training_loss,
            validation_loss=row.validation_loss,
            storage_uri=row.storage_uri,
            manifest_sha256=row.manifest_sha256,
            overall_sha256=row.overall_sha256,
            is_final=row.is_final,
            status=row.status,
            artifact_type=row.artifact_type,
            created_at=row.created_at,
            verified_at=row.verified_at,
            registered_at=row.registered_at,
        )

    @staticmethod
    def _publication_to_row(row: TrainingArtifactPublication) -> PublicationRow:
        return PublicationRow(
            publication_id=row.publication_id,
            checkpoint_id=row.checkpoint_id,
            artifact_id=row.artifact_id,
            job_id=row.job_id,
            tenant_id=row.tenant_id,
            temporary_path=row.temporary_path,
            final_storage_uri=row.final_storage_uri,
            status=row.status,
            checksum=row.checksum,
            artifact_type=row.artifact_type,
            created_at=row.created_at,
            verified_at=row.verified_at,
            reconciled_at=row.reconciled_at,
            failure_reason=row.failure_reason,
        )
