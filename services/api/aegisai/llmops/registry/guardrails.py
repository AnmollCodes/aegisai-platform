"""
AegisAI — LLMOps Guardrail Policy Registry Service

Provides versioned guardrail policy governance, rollout mode cataloging (OFF, SHADOW, ENFORCE),
scope isolation, transactional activation, and reproducibility backed by PostgreSQL.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import LLMOpsActivationAuditModel, LLMOpsGuardrailRegistryModel
from aegisai.llmops.errors import (
    ArtifactNotFoundError,
    DuplicateVersionError,
    ImmutableArtifactError,
    InvalidLifecycleTransitionError,
)
from aegisai.llmops.registry.contracts import (
    GuardrailPolicyArtifactRecord,
    RegistryLifecycleStatus,
    ScopeType,
    validate_lifecycle_transition,
)
from aegisai.logging import get_logger

logger = get_logger(__name__)


class GuardrailPolicyRegistry:
    """Governance service for guardrail policies, rollout modes, and lifecycle activations."""

    async def register_policy(
        self,
        session: AsyncSession,
        policy: GuardrailPolicyArtifactRecord,
    ) -> GuardrailPolicyArtifactRecord:
        """Register a new guardrail policy version.

        Raises:
            ImmutableArtifactError: If version exists in immutable status with modified content.
            DuplicateVersionError: If version exists with conflicting checksum.
        """
        tenant_uuid = uuid.UUID(policy.tenant_id) if policy.tenant_id else None

        stmt = (
            sa.select(LLMOpsGuardrailRegistryModel)
            .where(
                LLMOpsGuardrailRegistryModel.policy_id == policy.policy_id,
                LLMOpsGuardrailRegistryModel.version == policy.version,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsGuardrailRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsGuardrailRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        existing = result.scalar_one_or_none()

        if existing:
            if existing.checksum == policy.checksum:
                return self._to_record(existing)

            if existing.status in (
                RegistryLifecycleStatus.APPROVED.value,
                RegistryLifecycleStatus.ACTIVE.value,
                RegistryLifecycleStatus.DEPRECATED.value,
                RegistryLifecycleStatus.RETIRED.value,
            ):
                msg = (
                    f"Guardrail policy {policy.policy_id} version {policy.version} is immutable "
                    f"in status {existing.status}. Create a new version to modify policy rules."
                )
                raise ImmutableArtifactError(msg)

            msg = (
                f"Guardrail policy {policy.policy_id} version {policy.version} already exists "
                "with a different checksum. Version mutation prohibited."
            )
            raise DuplicateVersionError(msg)

        # Create new guardrail policy record
        db_policy = LLMOpsGuardrailRegistryModel(
            policy_id=policy.policy_id,
            version=policy.version,
            scope=policy.scope.value,
            tenant_id=tenant_uuid,
            rollout_mode=policy.rollout_mode,
            policy_document=policy.policy_document,
            rule_count=policy.rule_count,
            checksum=policy.checksum,
            status=policy.status.value,
            previous_active_version=policy.previous_active_version,
            created_at=policy.created_at,
            updated_at=policy.updated_at,
            approved_by=policy.approved_by,
        )
        session.add(db_policy)
        await session.flush()

        logger.info(
            "llmops_guardrail_policy_registered",
            policy_id=policy.policy_id,
            version=policy.version,
            rollout_mode=policy.rollout_mode,
            checksum=policy.checksum,
        )
        return self._to_record(db_policy)

    async def transition_status(
        self,
        session: AsyncSession,
        policy_id: str,
        version: str,
        target_status: RegistryLifecycleStatus,
        tenant_id: str | None = None,
        actor: str | None = None,
    ) -> GuardrailPolicyArtifactRecord:
        """Transition guardrail policy lifecycle status following the state machine."""
        if target_status == RegistryLifecycleStatus.ACTIVE:
            return await self.activate_policy(
                session, policy_id, version, tenant_id=tenant_id, actor=actor
            )

        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = (
            sa.select(LLMOpsGuardrailRegistryModel)
            .where(
                LLMOpsGuardrailRegistryModel.policy_id == policy_id,
                LLMOpsGuardrailRegistryModel.version == version,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsGuardrailRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsGuardrailRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        if not record:
            msg = f"Guardrail policy {policy_id} version {version} not found for specified scope."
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
            "llmops_guardrail_status_transitioned",
            policy_id=policy_id,
            version=version,
            from_status=current_status.value,
            to_status=target_status.value,
            actor=actor,
        )
        return self._to_record(record)

    async def activate_policy(
        self,
        session: AsyncSession,
        policy_id: str,
        version: str,
        tenant_id: str | None = None,
        actor: str | None = None,
        reason: str | None = None,
    ) -> GuardrailPolicyArtifactRecord:
        """Transactionally activate a guardrail policy version and deprecate previous in scope."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None

        # 1. Lock candidate version
        stmt_candidate = (
            sa.select(LLMOpsGuardrailRegistryModel)
            .where(
                LLMOpsGuardrailRegistryModel.policy_id == policy_id,
                LLMOpsGuardrailRegistryModel.version == version,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt_candidate = stmt_candidate.where(
                LLMOpsGuardrailRegistryModel.tenant_id == tenant_uuid
            )
        else:
            stmt_candidate = stmt_candidate.where(LLMOpsGuardrailRegistryModel.tenant_id.is_(None))

        candidate = (await session.execute(stmt_candidate)).scalar_one_or_none()
        if not candidate:
            msg = f"Guardrail policy {policy_id} version {version} not found for specified scope."
            raise ArtifactNotFoundError(msg)

        if candidate.status not in (
            RegistryLifecycleStatus.APPROVED.value,
            RegistryLifecycleStatus.DEPRECATED.value,
        ):
            msg = (
                f"Cannot activate guardrail policy {policy_id} version {version} in "
                f"status '{candidate.status}'. Version must be APPROVED or DEPRECATED."
            )
            raise InvalidLifecycleTransitionError(msg)

        # 2. Lock current active version
        stmt_active = (
            sa.select(LLMOpsGuardrailRegistryModel)
            .where(
                LLMOpsGuardrailRegistryModel.policy_id == policy_id,
                LLMOpsGuardrailRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt_active = stmt_active.where(LLMOpsGuardrailRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt_active = stmt_active.where(LLMOpsGuardrailRegistryModel.tenant_id.is_(None))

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
            artifact_type="guardrail_policy",
            artifact_id=policy_id,
            previous_version=previous_version,
            new_version=version,
            scope=candidate.scope,
            tenant_id=tenant_uuid,
            actor=actor,
            reason=reason or "Guardrail policy activated via registry governance",
            checksum=candidate.checksum,
            timestamp=datetime.now(UTC),
        )
        session.add(audit)
        await session.flush()

        logger.info(
            "llmops_guardrail_activated",
            policy_id=policy_id,
            activated_version=version,
            previous_version=previous_version,
            scope=candidate.scope,
            tenant_id=tenant_id,
            actor=actor,
        )
        return self._to_record(candidate)

    async def get_active_policy(
        self,
        session: AsyncSession,
        policy_id: str,
        tenant_id: str | None = None,
        allow_global_fallback: bool = True,
    ) -> GuardrailPolicyArtifactRecord | None:
        """Retrieve active guardrail policy, checking tenant scope first then global fallback."""
        if tenant_id:
            tenant_uuid = uuid.UUID(tenant_id)
            stmt_tenant = sa.select(LLMOpsGuardrailRegistryModel).where(
                LLMOpsGuardrailRegistryModel.policy_id == policy_id,
                LLMOpsGuardrailRegistryModel.tenant_id == tenant_uuid,
                LLMOpsGuardrailRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
            )
            result_tenant = await session.execute(stmt_tenant)
            record_tenant = result_tenant.scalar_one_or_none()
            if record_tenant:
                return self._to_record(record_tenant)

            if not allow_global_fallback:
                return None

        # Global scope query
        stmt_global = sa.select(LLMOpsGuardrailRegistryModel).where(
            LLMOpsGuardrailRegistryModel.policy_id == policy_id,
            LLMOpsGuardrailRegistryModel.tenant_id.is_(None),
            LLMOpsGuardrailRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
        )
        result_global = await session.execute(stmt_global)
        record_global = result_global.scalar_one_or_none()
        return self._to_record(record_global) if record_global else None

    async def get_policy_version(
        self,
        session: AsyncSession,
        policy_id: str,
        version: str,
        tenant_id: str | None = None,
    ) -> GuardrailPolicyArtifactRecord | None:
        """Retrieve a specific version of a guardrail policy in tenant or global scope."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = sa.select(LLMOpsGuardrailRegistryModel).where(
            LLMOpsGuardrailRegistryModel.policy_id == policy_id,
            LLMOpsGuardrailRegistryModel.version == version,
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsGuardrailRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsGuardrailRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        return self._to_record(record) if record else None

    async def list_policy_versions(
        self,
        session: AsyncSession,
        policy_id: str,
        tenant_id: str | None = None,
    ) -> list[GuardrailPolicyArtifactRecord]:
        """List all versions for a given guardrail policy in tenant or global scope."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = sa.select(LLMOpsGuardrailRegistryModel).where(
            LLMOpsGuardrailRegistryModel.policy_id == policy_id,
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsGuardrailRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsGuardrailRegistryModel.tenant_id.is_(None))

        stmt = stmt.order_by(LLMOpsGuardrailRegistryModel.created_at.desc())
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [self._to_record(r) for r in rows]

    async def get_by_checksum(
        self,
        session: AsyncSession,
        checksum: str,
        tenant_id: str | None = None,
    ) -> GuardrailPolicyArtifactRecord | None:
        """Find guardrail policy artifact by canonical checksum with tenant isolation."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = sa.select(LLMOpsGuardrailRegistryModel).where(
            LLMOpsGuardrailRegistryModel.checksum == checksum
        )
        if tenant_uuid is not None:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsGuardrailRegistryModel.tenant_id == tenant_uuid,
                    LLMOpsGuardrailRegistryModel.tenant_id.is_(None),
                )
            )
        else:
            stmt = stmt.where(LLMOpsGuardrailRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        return self._to_record(record) if record else None

    def _to_record(self, db_model: LLMOpsGuardrailRegistryModel) -> GuardrailPolicyArtifactRecord:
        return GuardrailPolicyArtifactRecord(
            policy_id=db_model.policy_id,
            version=db_model.version,
            scope=ScopeType(db_model.scope),
            tenant_id=str(db_model.tenant_id) if db_model.tenant_id else None,
            rollout_mode=db_model.rollout_mode,
            policy_document=db_model.policy_document or {},
            rule_count=db_model.rule_count,
            checksum=db_model.checksum,
            status=RegistryLifecycleStatus(db_model.status),
            previous_active_version=db_model.previous_active_version,
            created_at=db_model.created_at,
            updated_at=db_model.updated_at,
            activated_at=db_model.activated_at,
            approved_by=db_model.approved_by,
            retired_at=db_model.retired_at,
        )
