"""
AegisAI — Phase 8.3 TrainingOps Dataset & Version PostgreSQL Repository

Provides strictly tenant-scoped data access and immutability enforcement for:
- llmops.training_datasets (dataset parent metadata)
- llmops.training_dataset_versions (immutable version records and manifests)
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import TrainingDataset, TrainingDatasetVersion
from aegisai.training.enums import DatasetStatus
from aegisai.training.errors import DatasetImmutableError, DatasetLifecycleError


class TrainingDatasetRepository:
    """PostgreSQL repository for TrainingOps datasets and immutable version manifests."""

    async def create_dataset(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        name: str,
        description: str = "",
        created_by: str = "system",
        created_at: datetime | None = None,
    ) -> TrainingDataset:
        """Creates a parent training dataset collection for a tenant."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        now_utc = created_at or datetime.now(UTC)

        dataset = TrainingDataset(
            dataset_id=dataset_id,
            tenant_id=t_id,
            name=name,
            description=description,
            created_by=created_by,
            created_at=now_utc,
        )
        session.add(dataset)
        await session.flush()
        return dataset

    async def get_dataset(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
    ) -> TrainingDataset | None:
        """Retrieves a dataset parent record strictly filtered by tenant_id."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        stmt = sa.select(TrainingDataset).where(
            TrainingDataset.dataset_id == dataset_id,
            TrainingDataset.tenant_id == t_id,
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_datasets(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrainingDataset]:
        """Lists dataset parent records strictly scoped to tenant_id."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        stmt = (
            sa.select(TrainingDataset)
            .where(TrainingDataset.tenant_id == t_id)
            .order_by(TrainingDataset.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def create_version(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
        content_identity_sha256: str,
        materialization_sha256: str,
        manifest_sha256: str,
        sample_count: int,
        train_count: int,
        validation_count: int,
        test_count: int,
        storage_uri: str,
        format: str = "chat_messages",
        status: DatasetStatus | str = DatasetStatus.DRAFT,
        normalization_version: str = "v1.0.0",
        validator_version: str = "v1.0.0",
        dlp_policy_version: str = "v1.0.0",
        contamination_policy_version: str = "v1.0.0",
        validation_summary: dict[str, Any] | None = None,
        created_at: datetime | None = None,
    ) -> TrainingDatasetVersion:
        """Persists a new dataset version record for a validated dataset."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        now_utc = created_at or datetime.now(UTC)
        status_val = status.value if isinstance(status, DatasetStatus) else str(status)

        # Check for existing version under same dataset
        existing = await self.get_version(
            session, tenant_id=t_id, dataset_id=dataset_id, version=version
        )
        if existing is not None:
            if existing.status == DatasetStatus.APPROVED.value:
                raise DatasetImmutableError(
                    f"Dataset version '{dataset_id}:{version}' is already approved and immutable."
                )
            raise DatasetLifecycleError(
                f"Dataset version '{dataset_id}:{version}' already exists in status "
                f"'{existing.status}'."
            )

        version_record = TrainingDatasetVersion(
            dataset_id=dataset_id,
            version=version,
            tenant_id=t_id,
            format=format,
            content_identity_sha256=content_identity_sha256,
            materialization_sha256=materialization_sha256,
            manifest_sha256=manifest_sha256,
            sample_count=sample_count,
            train_count=train_count,
            validation_count=validation_count,
            test_count=test_count,
            storage_uri=storage_uri,
            status=status_val,
            normalization_version=normalization_version,
            validator_version=validator_version,
            dlp_policy_version=dlp_policy_version,
            contamination_policy_version=contamination_policy_version,
            validation_summary=validation_summary or {},
            created_at=now_utc,
            approved_at=now_utc if status_val == DatasetStatus.APPROVED.value else None,
        )
        session.add(version_record)
        await session.flush()
        return version_record

    async def get_version(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
    ) -> TrainingDatasetVersion | None:
        """Retrieves a dataset version strictly filtered by tenant_id, dataset_id, and version."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        stmt = sa.select(TrainingDatasetVersion).where(
            TrainingDatasetVersion.dataset_id == dataset_id,
            TrainingDatasetVersion.version == version,
            TrainingDatasetVersion.tenant_id == t_id,
        )
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    async def list_versions(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        limit: int = 100,
        offset: int = 0,
    ) -> list[TrainingDatasetVersion]:
        """Lists all versions of a dataset strictly filtered by tenant_id."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        stmt = (
            sa.select(TrainingDatasetVersion)
            .where(
                TrainingDatasetVersion.dataset_id == dataset_id,
                TrainingDatasetVersion.tenant_id == t_id,
            )
            .order_by(TrainingDatasetVersion.created_at.desc())
            .limit(limit)
            .offset(offset)
        )
        result = await session.execute(stmt)
        return list(result.scalars().all())

    async def approve_version(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
        now: datetime | None = None,
    ) -> TrainingDatasetVersion:
        """
        Transitions a dataset version to APPROVED status.
        Once APPROVED, a version becomes strictly immutable.
        """
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        record = await self.get_version(
            session, tenant_id=t_id, dataset_id=dataset_id, version=version
        )
        if record is None:
            raise DatasetLifecycleError(f"Dataset version '{dataset_id}:{version}' not found.")

        if record.status == DatasetStatus.APPROVED.value:
            return record

        if record.status not in (DatasetStatus.DRAFT.value, DatasetStatus.VALIDATING.value):
            raise DatasetLifecycleError(
                f"Cannot approve dataset version '{dataset_id}:{version}' "
                f"in status '{record.status}'."
            )

        now_utc = now or datetime.now(UTC)
        record.status = DatasetStatus.APPROVED.value
        record.approved_at = now_utc
        await session.flush()
        return record

    async def reject_version(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
        reason: str | None = None,
    ) -> TrainingDatasetVersion:
        """Transitions a dataset version to REJECTED status."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        record = await self.get_version(
            session, tenant_id=t_id, dataset_id=dataset_id, version=version
        )
        if record is None:
            raise DatasetLifecycleError(f"Dataset version '{dataset_id}:{version}' not found.")

        if record.status == DatasetStatus.APPROVED.value:
            raise DatasetImmutableError(
                f"Cannot reject approved immutable dataset version '{dataset_id}:{version}'."
            )

        record.status = DatasetStatus.REJECTED.value
        if reason:
            summary = dict(record.validation_summary)
            summary["rejection_reason"] = reason
            record.validation_summary = summary
        await session.flush()
        return record

    async def retire_version(
        self,
        session: AsyncSession,
        *,
        tenant_id: uuid.UUID | str,
        dataset_id: str,
        version: str,
        now: datetime | None = None,
    ) -> TrainingDatasetVersion:
        """Retires an approved dataset version without deleting forensic history."""
        t_id = uuid.UUID(str(tenant_id)) if isinstance(tenant_id, str) else tenant_id
        record = await self.get_version(
            session, tenant_id=t_id, dataset_id=dataset_id, version=version
        )
        if record is None:
            raise DatasetLifecycleError(f"Dataset version '{dataset_id}:{version}' not found.")

        now_utc = now or datetime.now(UTC)
        record.status = DatasetStatus.RETIRED.value
        record.retired_at = now_utc
        await session.flush()
        return record
