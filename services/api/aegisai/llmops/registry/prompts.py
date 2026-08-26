"""
AegisAI — LLMOps Prompt Registry Service

Provides versioned prompt template cataloging, scope isolation (GLOBAL vs TENANT),
transactional activation, and immutable historical reproducibility backed by PostgreSQL.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import LLMOpsActivationAuditModel, LLMOpsPromptRegistryModel
from aegisai.llmops.errors import (
    ArtifactNotFoundError,
    DuplicateVersionError,
    ImmutableArtifactError,
    InvalidLifecycleTransitionError,
)
from aegisai.llmops.registry.contracts import (
    PromptArtifactRecord,
    RegistryLifecycleStatus,
    ScopeType,
    validate_lifecycle_transition,
)
from aegisai.logging import get_logger

logger = get_logger(__name__)


class PromptRegistry:
    """Governance service for prompt registrations, scoping, and lifecycle activations."""

    async def register_prompt(
        self,
        session: AsyncSession,
        prompt: PromptArtifactRecord,
    ) -> PromptArtifactRecord:
        """Register a new prompt template version.

        Raises:
            ImmutableArtifactError: If version exists in immutable status with different content.
            DuplicateVersionError: If version exists with conflicting checksum.
        """
        tenant_uuid = uuid.UUID(prompt.tenant_id) if prompt.tenant_id else None

        stmt = (
            sa.select(LLMOpsPromptRegistryModel)
            .where(
                LLMOpsPromptRegistryModel.prompt_id == prompt.prompt_id,
                LLMOpsPromptRegistryModel.version == prompt.version,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsPromptRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsPromptRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        existing = result.scalar_one_or_none()

        if existing:
            if existing.checksum == prompt.checksum:
                return self._to_record(existing)
            if existing.status in (
                RegistryLifecycleStatus.APPROVED.value,
                RegistryLifecycleStatus.ACTIVE.value,
                RegistryLifecycleStatus.DEPRECATED.value,
                RegistryLifecycleStatus.RETIRED.value,
            ):
                msg = (
                    f"Prompt {prompt.prompt_id} version {prompt.version} is immutable in "
                    f"status {existing.status}. Create a new version to modify template content."
                )
                raise ImmutableArtifactError(msg)

            msg = (
                f"Prompt {prompt.prompt_id} version {prompt.version} already exists with a "
                "different checksum. Version mutation prohibited."
            )
            raise DuplicateVersionError(msg)

        # Create new prompt version record
        db_prompt = LLMOpsPromptRegistryModel(
            prompt_id=prompt.prompt_id,
            version=prompt.version,
            scope=prompt.scope.value,
            tenant_id=tenant_uuid,
            system_template=prompt.system_template,
            user_template=prompt.user_template,
            parameters=prompt.parameters,
            checksum=prompt.checksum,
            status=prompt.status.value,
            previous_active_version=prompt.previous_active_version,
            created_at=prompt.created_at,
            updated_at=prompt.updated_at,
            approved_by=prompt.approved_by,
        )
        session.add(db_prompt)
        await session.flush()

        logger.info(
            "llmops_prompt_registered",
            prompt_id=prompt.prompt_id,
            version=prompt.version,
            scope=prompt.scope.value,
            tenant_id=prompt.tenant_id,
            checksum=prompt.checksum,
        )
        return self._to_record(db_prompt)

    async def transition_status(
        self,
        session: AsyncSession,
        prompt_id: str,
        version: str,
        target_status: RegistryLifecycleStatus,
        tenant_id: str | None = None,
        actor: str | None = None,
    ) -> PromptArtifactRecord:
        """Transition prompt lifecycle status following the state machine."""
        if target_status == RegistryLifecycleStatus.ACTIVE:
            return await self.activate_prompt(
                session, prompt_id, version, tenant_id=tenant_id, actor=actor
            )

        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = (
            sa.select(LLMOpsPromptRegistryModel)
            .where(
                LLMOpsPromptRegistryModel.prompt_id == prompt_id,
                LLMOpsPromptRegistryModel.version == version,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsPromptRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsPromptRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        if not record:
            msg = f"Prompt {prompt_id} version {version} not found for specified scope."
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
            "llmops_prompt_status_transitioned",
            prompt_id=prompt_id,
            version=version,
            from_status=current_status.value,
            to_status=target_status.value,
            actor=actor,
        )
        return self._to_record(record)

    async def activate_prompt(
        self,
        session: AsyncSession,
        prompt_id: str,
        version: str,
        tenant_id: str | None = None,
        actor: str | None = None,
        reason: str | None = None,
    ) -> PromptArtifactRecord:
        """Transactionally activate a prompt version and deprecate previous in scope."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None

        # 1. Lock and validate candidate version
        stmt_candidate = (
            sa.select(LLMOpsPromptRegistryModel)
            .where(
                LLMOpsPromptRegistryModel.prompt_id == prompt_id,
                LLMOpsPromptRegistryModel.version == version,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt_candidate = stmt_candidate.where(
                LLMOpsPromptRegistryModel.tenant_id == tenant_uuid
            )
        else:
            stmt_candidate = stmt_candidate.where(LLMOpsPromptRegistryModel.tenant_id.is_(None))

        candidate = (await session.execute(stmt_candidate)).scalar_one_or_none()
        if not candidate:
            msg = f"Prompt {prompt_id} version {version} not found for specified scope."
            raise ArtifactNotFoundError(msg)

        if candidate.status not in (
            RegistryLifecycleStatus.APPROVED.value,
            RegistryLifecycleStatus.DEPRECATED.value,
        ):
            msg = (
                f"Cannot activate prompt {prompt_id} version {version} in "
                f"status '{candidate.status}'. Version must be APPROVED or DEPRECATED."
            )
            raise InvalidLifecycleTransitionError(msg)

        # 2. Lock current active version in the same scope
        stmt_active = (
            sa.select(LLMOpsPromptRegistryModel)
            .where(
                LLMOpsPromptRegistryModel.prompt_id == prompt_id,
                LLMOpsPromptRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt_active = stmt_active.where(LLMOpsPromptRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt_active = stmt_active.where(LLMOpsPromptRegistryModel.tenant_id.is_(None))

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
            artifact_type="prompt",
            artifact_id=prompt_id,
            previous_version=previous_version,
            new_version=version,
            scope=candidate.scope,
            tenant_id=tenant_uuid,
            actor=actor,
            reason=reason or "Prompt activated via registry governance",
            checksum=candidate.checksum,
            timestamp=datetime.now(UTC),
        )
        session.add(audit)
        await session.flush()

        logger.info(
            "llmops_prompt_activated",
            prompt_id=prompt_id,
            activated_version=version,
            previous_version=previous_version,
            scope=candidate.scope,
            tenant_id=tenant_id,
            actor=actor,
        )
        return self._to_record(candidate)

    async def get_active_prompt(
        self,
        session: AsyncSession,
        prompt_id: str,
        tenant_id: str | None = None,
        allow_global_fallback: bool = True,
    ) -> PromptArtifactRecord | None:
        """Retrieve active prompt, checking tenant scope first then global fallback."""
        if tenant_id:
            tenant_uuid = uuid.UUID(tenant_id)
            stmt_tenant = sa.select(LLMOpsPromptRegistryModel).where(
                LLMOpsPromptRegistryModel.prompt_id == prompt_id,
                LLMOpsPromptRegistryModel.tenant_id == tenant_uuid,
                LLMOpsPromptRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
            )
            result_tenant = await session.execute(stmt_tenant)
            record_tenant = result_tenant.scalar_one_or_none()
            if record_tenant:
                return self._to_record(record_tenant)

            if not allow_global_fallback:
                return None

        # Global scope query
        stmt_global = sa.select(LLMOpsPromptRegistryModel).where(
            LLMOpsPromptRegistryModel.prompt_id == prompt_id,
            LLMOpsPromptRegistryModel.tenant_id.is_(None),
            LLMOpsPromptRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
        )
        result_global = await session.execute(stmt_global)
        record_global = result_global.scalar_one_or_none()
        return self._to_record(record_global) if record_global else None

    async def get_prompt_version(
        self,
        session: AsyncSession,
        prompt_id: str,
        version: str,
        tenant_id: str | None = None,
    ) -> PromptArtifactRecord | None:
        """Retrieve a specific version of a prompt in tenant or global scope."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = sa.select(LLMOpsPromptRegistryModel).where(
            LLMOpsPromptRegistryModel.prompt_id == prompt_id,
            LLMOpsPromptRegistryModel.version == version,
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsPromptRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsPromptRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        return self._to_record(record) if record else None

    async def list_prompt_versions(
        self,
        session: AsyncSession,
        prompt_id: str,
        tenant_id: str | None = None,
    ) -> list[PromptArtifactRecord]:
        """List all versions for a given prompt in tenant or global scope."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = sa.select(LLMOpsPromptRegistryModel).where(
            LLMOpsPromptRegistryModel.prompt_id == prompt_id,
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsPromptRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsPromptRegistryModel.tenant_id.is_(None))

        stmt = stmt.order_by(LLMOpsPromptRegistryModel.created_at.desc())
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [self._to_record(r) for r in rows]

    async def get_by_checksum(
        self,
        session: AsyncSession,
        checksum: str,
        tenant_id: str | None = None,
    ) -> PromptArtifactRecord | None:
        """Find prompt artifact by canonical checksum with tenant isolation."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = sa.select(LLMOpsPromptRegistryModel).where(
            LLMOpsPromptRegistryModel.checksum == checksum
        )
        if tenant_uuid is not None:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsPromptRegistryModel.tenant_id == tenant_uuid,
                    LLMOpsPromptRegistryModel.tenant_id.is_(None),
                )
            )
        else:
            stmt = stmt.where(LLMOpsPromptRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        return self._to_record(record) if record else None

    def _to_record(self, db_model: LLMOpsPromptRegistryModel) -> PromptArtifactRecord:
        return PromptArtifactRecord(
            prompt_id=db_model.prompt_id,
            version=db_model.version,
            scope=ScopeType(db_model.scope),
            tenant_id=str(db_model.tenant_id) if db_model.tenant_id else None,
            system_template=db_model.system_template,
            user_template=db_model.user_template,
            parameters=db_model.parameters or {},
            checksum=db_model.checksum,
            status=RegistryLifecycleStatus(db_model.status),
            previous_active_version=db_model.previous_active_version,
            created_at=db_model.created_at,
            updated_at=db_model.updated_at,
            activated_at=db_model.activated_at,
            approved_by=db_model.approved_by,
            retired_at=db_model.retired_at,
        )
