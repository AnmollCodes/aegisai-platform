"""
AegisAI — LLMOps Retrieval Config Registry Service

Provides versioned RAG retrieval configuration governance, vector dimension validation,
scope isolation, transactional activation, and reproducibility backed by PostgreSQL.
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime

import sqlalchemy as sa
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import LLMOpsActivationAuditModel, LLMOpsRetrievalRegistryModel
from aegisai.llmops.errors import (
    ArtifactNotFoundError,
    DuplicateVersionError,
    ImmutableArtifactError,
    InvalidLifecycleTransitionError,
)
from aegisai.llmops.registry.contracts import (
    RegistryLifecycleStatus,
    RetrievalConfigArtifactRecord,
    ScopeType,
    validate_lifecycle_transition,
)
from aegisai.logging import get_logger

logger = get_logger(__name__)


class RetrievalConfigRegistry:
    """Governance service for RAG retrieval configurations and lifecycle activations."""

    async def register_config(
        self,
        session: AsyncSession,
        config: RetrievalConfigArtifactRecord,
    ) -> RetrievalConfigArtifactRecord:
        """Register a new retrieval configuration version.

        Raises:
            ImmutableArtifactError: If version exists in immutable status with different parameters.
            DuplicateVersionError: If version exists with conflicting checksum.
        """
        tenant_uuid = uuid.UUID(config.tenant_id) if config.tenant_id else None

        stmt = (
            sa.select(LLMOpsRetrievalRegistryModel)
            .where(
                LLMOpsRetrievalRegistryModel.config_id == config.config_id,
                LLMOpsRetrievalRegistryModel.version == config.version,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsRetrievalRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsRetrievalRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        existing = result.scalar_one_or_none()

        if existing:
            if existing.checksum == config.checksum:
                return self._to_record(existing)

            if existing.status in (
                RegistryLifecycleStatus.APPROVED.value,
                RegistryLifecycleStatus.ACTIVE.value,
                RegistryLifecycleStatus.DEPRECATED.value,
                RegistryLifecycleStatus.RETIRED.value,
            ):
                msg = (
                    f"Retrieval config {config.config_id} version {config.version} is "
                    f"immutable in status {existing.status}. Create a new version to "
                    "modify retrieval parameters."
                )
                raise ImmutableArtifactError(msg)

            msg = (
                f"Retrieval config {config.config_id} version {config.version} already exists with "
                "a different checksum. Version mutation prohibited."
            )
            raise DuplicateVersionError(msg)

        # Create new retrieval config record
        db_config = LLMOpsRetrievalRegistryModel(
            config_id=config.config_id,
            version=config.version,
            scope=config.scope.value,
            tenant_id=tenant_uuid,
            embedding_model=config.embedding_model,
            embedding_dimension=config.embedding_dimension,
            vector_store=config.vector_store,
            retrieval_mode=config.retrieval_mode,
            chunk_size=config.chunk_size,
            chunk_overlap=config.chunk_overlap,
            top_k=config.top_k,
            rrf_k=config.rrf_k,
            rrf_weight_dense=config.rrf_weight_dense,
            rrf_weight_sparse=config.rrf_weight_sparse,
            reranker_model=config.reranker_model,
            parameters=config.parameters,
            checksum=config.checksum,
            status=config.status.value,
            previous_active_version=config.previous_active_version,
            created_at=config.created_at,
            updated_at=config.updated_at,
            approved_by=config.approved_by,
        )
        session.add(db_config)
        await session.flush()

        logger.info(
            "llmops_retrieval_config_registered",
            config_id=config.config_id,
            version=config.version,
            embedding_model=config.embedding_model,
            checksum=config.checksum,
        )
        return self._to_record(db_config)

    async def transition_status(
        self,
        session: AsyncSession,
        config_id: str,
        version: str,
        target_status: RegistryLifecycleStatus,
        tenant_id: str | None = None,
        actor: str | None = None,
    ) -> RetrievalConfigArtifactRecord:
        """Transition retrieval config lifecycle status following the state machine."""
        if target_status == RegistryLifecycleStatus.ACTIVE:
            return await self.activate_config(
                session, config_id, version, tenant_id=tenant_id, actor=actor
            )

        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = (
            sa.select(LLMOpsRetrievalRegistryModel)
            .where(
                LLMOpsRetrievalRegistryModel.config_id == config_id,
                LLMOpsRetrievalRegistryModel.version == version,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsRetrievalRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsRetrievalRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        if not record:
            msg = f"Retrieval config {config_id} version {version} not found for specified scope."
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
            "llmops_retrieval_status_transitioned",
            config_id=config_id,
            version=version,
            from_status=current_status.value,
            to_status=target_status.value,
            actor=actor,
        )
        return self._to_record(record)

    async def activate_config(
        self,
        session: AsyncSession,
        config_id: str,
        version: str,
        tenant_id: str | None = None,
        actor: str | None = None,
        reason: str | None = None,
    ) -> RetrievalConfigArtifactRecord:
        """Transactionally activate a retrieval config version and deprecate previous in scope."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None

        # 1. Lock candidate version
        stmt_candidate = (
            sa.select(LLMOpsRetrievalRegistryModel)
            .where(
                LLMOpsRetrievalRegistryModel.config_id == config_id,
                LLMOpsRetrievalRegistryModel.version == version,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt_candidate = stmt_candidate.where(
                LLMOpsRetrievalRegistryModel.tenant_id == tenant_uuid
            )
        else:
            stmt_candidate = stmt_candidate.where(LLMOpsRetrievalRegistryModel.tenant_id.is_(None))

        candidate = (await session.execute(stmt_candidate)).scalar_one_or_none()
        if not candidate:
            msg = f"Retrieval config {config_id} version {version} not found for specified scope."
            raise ArtifactNotFoundError(msg)

        if candidate.status not in (
            RegistryLifecycleStatus.APPROVED.value,
            RegistryLifecycleStatus.DEPRECATED.value,
        ):
            msg = (
                f"Cannot activate retrieval config {config_id} version {version} in "
                f"status '{candidate.status}'. Version must be APPROVED or DEPRECATED."
            )
            raise InvalidLifecycleTransitionError(msg)

        # 2. Lock current active version
        stmt_active = (
            sa.select(LLMOpsRetrievalRegistryModel)
            .where(
                LLMOpsRetrievalRegistryModel.config_id == config_id,
                LLMOpsRetrievalRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
            )
            .with_for_update()
        )
        if tenant_uuid is not None:
            stmt_active = stmt_active.where(LLMOpsRetrievalRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt_active = stmt_active.where(LLMOpsRetrievalRegistryModel.tenant_id.is_(None))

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
            artifact_type="retrieval_config",
            artifact_id=config_id,
            previous_version=previous_version,
            new_version=version,
            scope=candidate.scope,
            tenant_id=tenant_uuid,
            actor=actor,
            reason=reason or "Retrieval configuration activated via registry governance",
            checksum=candidate.checksum,
            timestamp=datetime.now(UTC),
        )
        session.add(audit)
        await session.flush()

        logger.info(
            "llmops_retrieval_activated",
            config_id=config_id,
            activated_version=version,
            previous_version=previous_version,
            scope=candidate.scope,
            tenant_id=tenant_id,
            actor=actor,
        )
        return self._to_record(candidate)

    async def get_active_config(
        self,
        session: AsyncSession,
        config_id: str,
        tenant_id: str | None = None,
        allow_global_fallback: bool = True,
    ) -> RetrievalConfigArtifactRecord | None:
        """Retrieve active retrieval config, checking tenant scope first then global fallback."""
        if tenant_id:
            tenant_uuid = uuid.UUID(tenant_id)
            stmt_tenant = sa.select(LLMOpsRetrievalRegistryModel).where(
                LLMOpsRetrievalRegistryModel.config_id == config_id,
                LLMOpsRetrievalRegistryModel.tenant_id == tenant_uuid,
                LLMOpsRetrievalRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
            )
            result_tenant = await session.execute(stmt_tenant)
            record_tenant = result_tenant.scalar_one_or_none()
            if record_tenant:
                return self._to_record(record_tenant)

            if not allow_global_fallback:
                return None

        # Global scope query
        stmt_global = sa.select(LLMOpsRetrievalRegistryModel).where(
            LLMOpsRetrievalRegistryModel.config_id == config_id,
            LLMOpsRetrievalRegistryModel.tenant_id.is_(None),
            LLMOpsRetrievalRegistryModel.status == RegistryLifecycleStatus.ACTIVE.value,
        )
        result_global = await session.execute(stmt_global)
        record_global = result_global.scalar_one_or_none()
        return self._to_record(record_global) if record_global else None

    async def get_config_version(
        self,
        session: AsyncSession,
        config_id: str,
        version: str,
        tenant_id: str | None = None,
    ) -> RetrievalConfigArtifactRecord | None:
        """Retrieve a specific version of a retrieval config in tenant or global scope."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = sa.select(LLMOpsRetrievalRegistryModel).where(
            LLMOpsRetrievalRegistryModel.config_id == config_id,
            LLMOpsRetrievalRegistryModel.version == version,
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsRetrievalRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsRetrievalRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        return self._to_record(record) if record else None

    async def list_config_versions(
        self,
        session: AsyncSession,
        config_id: str,
        tenant_id: str | None = None,
    ) -> list[RetrievalConfigArtifactRecord]:
        """List all versions for a given retrieval config in tenant or global scope."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = sa.select(LLMOpsRetrievalRegistryModel).where(
            LLMOpsRetrievalRegistryModel.config_id == config_id,
        )
        if tenant_uuid is not None:
            stmt = stmt.where(LLMOpsRetrievalRegistryModel.tenant_id == tenant_uuid)
        else:
            stmt = stmt.where(LLMOpsRetrievalRegistryModel.tenant_id.is_(None))

        stmt = stmt.order_by(LLMOpsRetrievalRegistryModel.created_at.desc())
        result = await session.execute(stmt)
        rows = result.scalars().all()
        return [self._to_record(r) for r in rows]

    async def get_by_checksum(
        self,
        session: AsyncSession,
        checksum: str,
        tenant_id: str | None = None,
    ) -> RetrievalConfigArtifactRecord | None:
        """Find retrieval config artifact by canonical checksum with tenant isolation."""
        tenant_uuid = uuid.UUID(tenant_id) if tenant_id else None
        stmt = sa.select(LLMOpsRetrievalRegistryModel).where(
            LLMOpsRetrievalRegistryModel.checksum == checksum
        )
        if tenant_uuid is not None:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsRetrievalRegistryModel.tenant_id == tenant_uuid,
                    LLMOpsRetrievalRegistryModel.tenant_id.is_(None),
                )
            )
        else:
            stmt = stmt.where(LLMOpsRetrievalRegistryModel.tenant_id.is_(None))

        result = await session.execute(stmt)
        record = result.scalar_one_or_none()
        return self._to_record(record) if record else None

    def _to_record(self, db_model: LLMOpsRetrievalRegistryModel) -> RetrievalConfigArtifactRecord:
        return RetrievalConfigArtifactRecord(
            config_id=db_model.config_id,
            version=db_model.version,
            scope=ScopeType(db_model.scope),
            tenant_id=str(db_model.tenant_id) if db_model.tenant_id else None,
            embedding_model=db_model.embedding_model,
            embedding_dimension=db_model.embedding_dimension,
            vector_store=db_model.vector_store,
            retrieval_mode=db_model.retrieval_mode,
            chunk_size=db_model.chunk_size,
            chunk_overlap=db_model.chunk_overlap,
            top_k=db_model.top_k,
            rrf_k=db_model.rrf_k,
            rrf_weight_dense=float(db_model.rrf_weight_dense),
            rrf_weight_sparse=float(db_model.rrf_weight_sparse),
            reranker_model=db_model.reranker_model,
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
