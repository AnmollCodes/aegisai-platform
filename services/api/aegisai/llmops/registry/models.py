"""
AegisAI — LLMOps Model Registry Service

Provides versioned model cataloging, capability tracking, transactional activation,
and immutable historical reproducibility backed by PostgreSQL.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import LLMOpsActivationAuditModel, LLMOpsModelRegistryModel
from aegisai.llmops.errors import (
    ArtifactNotFoundError,
    DuplicateVersionError,
    ImmutableArtifactError,
    InvalidLifecycleTransitionError,
)
from aegisai.llmops.registry.contracts import (
    ModelArtifactRecord,
    ModelAvailabilityStatus,
    ModelCapabilities,
    ModelFallbackRole,
    RegistryLifecycleStatus,
    ScopeType,
    validate_lifecycle_transition,
)
from aegisai.logging import get_logger

logger = get_logger(__name__)


class ModelRegistry:
    """Governance service for model registrations and lifecycle activations."""

    async def register_model(
        self,
        session: AsyncSession,
        model: ModelArtifactRecord,
    ) -> ModelArtifactRecord:
        """Register a new model configuration version.

        Raises:
            ImmutableArtifactError: If version exists with immutable status and different content.
            DuplicateVersionError: If version exists with conflicting checksum.
        """
        stmt = (
            sa.select(LLMOpsModelRegistryModel)
            .where(
                LLMOpsModelRegistryModel.model_id == model.model_id,
                LLMOpsModelRegistryModel.version == model.version,
            )
            .with_for_update()
        )
        result = await session.execute(stmt)
        existing = result.scalar_one_or_none()

        if existing:
            if existing.checksum == model.checksum:
                return self._to_record(existing)

            # Checksum mismatch on existing version
            if existing.status in (
                RegistryLifecycleStatus.APPROVED.value,
                RegistryLifecycleStatus.ACTIVE.value,
                RegistryLifecycleStatus.DEPRECATED.value,
                RegistryLifecycleStatus.RETIRED.value,
            ):
                msg = (
                    f"Model {model.model_id} version {model.version} is immutable in "
                    f"status {existing.status}. Create a new version to modify configuration."
                )
                raise ImmutableArtifactError(msg)

            msg = (
                f"Model {model.model_id} version {model.version} already exists with a "
                "different checksum. Version mutation prohibited."
            )
            raise DuplicateVersionError(msg)

        # Create new model version record
        db_model = LLMOpsModelRegistryModel(
            model_id=model.model_id,
            version=model.version,
            provider_name=model.provider_name,
            requested_model=model.requested_model,
            actual_serving_model=model.actual_serving_model,
            display_name=model.display_name,
            context_window=model.context_window,
            capabilities=model.capabilities.model_dump(),
            pricing_prompt_per_1m=model.pricing_prompt_per_1m,
            pricing_completion_per_1m=model.pricing_completion_per_1m,
            pricing_known=model.pricing_known,
            fallback_role=model.fallback_role.value,
            fallback_model_id=model.fallback_model_id,
            availability_status=model.availability_status.value,
            status=model.status.value,
            checksum=model.checksum,
            previous_active_version=model.previous_active_version,
            created_at=model.created_at,
            updated_at=model.updated_at,
            approved_by=model.approved_by,
        )
        session.add(db_model)
        await session.flush()

        logger.info(
            "llmops_model_registered",
            model_id=model.model_id,
            version=model.version,
            checksum=model.checksum,
        )
        return self._to_record(db_model)

    async def transition_status(
        self,
        session: AsyncSession,
        model_id: str,
        version: str,
        target_status: RegistryLifecycleStatus,
        actor: str | None = None,
    ) -> ModelArtifactRecord:
        """Transition model lifecycle status following the state machine."""
        if target_status == RegistryLifecycleStatus.ACTIVE:
            return await self.activate_model(session, model_id, version, actor=actor)

        stmt = (
            sa.select(LLMOpsModelRegistryModel)
            .where(
                LLMOpsModelRegistryModel.model_id == model_id,
                LLMOpsModelRegistryModel.version == version,
            )
            .with_for_update()
        )
        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        if not record:
            msg = f"Model {model_id} version {version} not found."
            raise ArtifactNotFoundError(msg)

        current_status = RegistryLifecycleStatus(record.status)
        validate_lifecycle_transition(current_status, target_status)

        record.status = target_status.value
        record.updated_at = datetime.now(UTC)
        if target_status == RegistryLifecycleStatus.APPROVED:
            record.approved_by = actor
        elif target_status == RegistryLifecycleStatus.RETIRED:
            record.retired_at = datetime.now(UTC)

        await session.flush()
        logger.info(
            "llmops_model_status_transitioned",
            model_id=model_id,
            version=version,
            from_status=current_status.value,
            to_status=target_status.value,
            actor=actor,
        )
        return self._to_record(record)

    async def activate_model(
        self,
        session: AsyncSession,
        model_id: str,
        version: str,
        actor: str | None = None,
        reason: str | None = None,
    ) -> ModelArtifactRecord:
        """Transactionally activate a candidate model version and deprecate previous in scope."""
        # 1. Lock and validate candidate version
        stmt_candidate = (
            sa.select(LLMOpsModelRegistryModel)
            .where(
                LLMOpsModelRegistryModel.model_id == model_id,
                LLMOpsModelRegistryModel.version == version,
            )
            .with_for_update()
        )
        candidate = (await session.execute(stmt_candidate)).scalar_one_or_none()
        if not candidate:
            msg = f"Model {model_id} version {version} not found."
            raise ArtifactNotFoundError(msg)

        if candidate.status not in (
            RegistryLifecycleStatus.APPROVED.value,
            RegistryLifecycleStatus.DEPRECATED.value,
        ):
            msg = (
                f"Cannot activate model {model_id} version {version} in "
                f"status '{candidate.status}'. Version must be APPROVED or DEPRECATED."
            )
            raise InvalidLifecycleTransitionError(msg)

        # 2. Lock current active version
        stmt_active = (
            sa.select(LLMOpsModelRegistryModel)
            .where(
                LLMOpsModelRegistryModel.model_id == model_id,
                LLMOpsModelRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
            )
            .with_for_update()
        )
        current_active = (await session.execute(stmt_active)).scalar_one_or_none()

        previous_version: str | None = None
        if current_active:
            if current_active.version == candidate.version:
                return self._to_record(candidate)  # Already active
            previous_version = current_active.version
            current_active.status = RegistryLifecycleStatus.DEPRECATED.value
            current_active.updated_at = datetime.now(UTC)
            await session.flush()

        # 3. Promote candidate
        candidate.status = RegistryLifecycleStatus.ACTIVE.value
        candidate.previous_active_version = previous_version
        candidate.activated_at = datetime.now(UTC)
        candidate.updated_at = datetime.now(UTC)

        # 4. Record audit event
        audit = LLMOpsActivationAuditModel(
            audit_id=uuid.uuid4(),
            artifact_type="model",
            artifact_id=model_id,
            previous_version=previous_version,
            new_version=version,
            scope=ScopeType.GLOBAL.value,
            tenant_id=None,
            actor=actor,
            reason=reason or "Model activated via registry governance",
            checksum=candidate.checksum,
            timestamp=datetime.now(UTC),
        )
        session.add(audit)
        await session.flush()

        logger.info(
            "llmops_model_activated",
            model_id=model_id,
            activated_version=version,
            previous_version=previous_version,
            actor=actor,
        )
        return self._to_record(candidate)

    async def get_active_model(
        self,
        session: AsyncSession,
        model_id: str,
    ) -> ModelArtifactRecord | None:
        """Retrieve the currently active model configuration."""
        stmt = sa.select(LLMOpsModelRegistryModel).where(
            LLMOpsModelRegistryModel.model_id == model_id,
            LLMOpsModelRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
        )
        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        return self._to_record(record) if record else None

    async def get_model_version(
        self,
        session: AsyncSession,
        model_id: str,
        version: str,
    ) -> ModelArtifactRecord | None:
        """Retrieve a specific historical or current version of a model."""
        stmt = sa.select(LLMOpsModelRegistryModel).where(
            LLMOpsModelRegistryModel.model_id == model_id,
            LLMOpsModelRegistryModel.version == version,
        )
        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        return self._to_record(record) if record else None

    async def list_model_versions(
        self,
        session: AsyncSession,
        model_id: str,
    ) -> list[ModelArtifactRecord]:
        """List all registered versions for a given model ID."""
        stmt = (
            sa.select(LLMOpsModelRegistryModel)
            .where(LLMOpsModelRegistryModel.model_id == model_id)
            .order_by(LLMOpsModelRegistryModel.created_at.desc())
        )
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [self._to_record(r) for r in rows]

    async def get_by_checksum(
        self,
        session: AsyncSession,
        checksum: str,
    ) -> ModelArtifactRecord | None:
        """Find model artifact by canonical checksum."""
        stmt = sa.select(LLMOpsModelRegistryModel).where(
            LLMOpsModelRegistryModel.checksum == checksum
        )
        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        return self._to_record(record) if record else None

    def _to_record(self, db_model: LLMOpsModelRegistryModel) -> ModelArtifactRecord:
        caps = ModelCapabilities(**(db_model.capabilities or {}))
        return ModelArtifactRecord(
            model_id=db_model.model_id,
            version=db_model.version,
            provider_name=db_model.provider_name,
            requested_model=db_model.requested_model,
            actual_serving_model=db_model.actual_serving_model,
            display_name=db_model.display_name,
            context_window=db_model.context_window,
            capabilities=caps,
            pricing_prompt_per_1m=float(db_model.pricing_prompt_per_1m)
            if db_model.pricing_prompt_per_1m is not None
            else None,
            pricing_completion_per_1m=float(db_model.pricing_completion_per_1m)
            if db_model.pricing_completion_per_1m is not None
            else None,
            pricing_known=db_model.pricing_known,
            fallback_role=ModelFallbackRole(db_model.fallback_role),
            fallback_model_id=db_model.fallback_model_id,
            availability_status=ModelAvailabilityStatus(db_model.availability_status),
            status=RegistryLifecycleStatus(db_model.status),
            checksum=db_model.checksum,
            previous_active_version=db_model.previous_active_version,
            created_at=db_model.created_at,
            updated_at=db_model.updated_at,
            activated_at=db_model.activated_at,
            approved_by=db_model.approved_by,
            retired_at=db_model.retired_at,
        )
