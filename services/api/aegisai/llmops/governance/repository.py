"""
AegisAI — LLMOps Phase 7.7 Promotion & Rollback Governance Repository

Provides database persistence and concurrency control for:
- Promotion policies and approval constraints
- Governed promotion requests with idempotency and row-locking
- Reviewer approval records
- Rollback requests and execution status
- Immutable audit event logging
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.database.models import (
    LLMOpsPromotionApprovalModel,
    LLMOpsPromotionAuditEventModel,
    LLMOpsPromotionPolicyModel,
    LLMOpsPromotionRequestModel,
    LLMOpsRollbackRequestModel,
)
from aegisai.errors import NotFoundError
from aegisai.llmops.governance.contracts import (
    ApprovalDecision,
    ApprovalMode,
    ArtifactType,
    PromotionApprovalRecord,
    PromotionAuditEventRecord,
    PromotionEvidenceRecord,
    PromotionPolicyRecord,
    PromotionRequestRecord,
    PromotionStatus,
    RollbackRequestRecord,
    RollbackStatus,
)
from aegisai.llmops.registry.contracts import ScopeType
from aegisai.logging import get_logger

logger = get_logger(__name__)


class LLMOpsGovernanceRepository:
    """Repository managing governance persistence, row locking, and tenant isolation."""

    # ─── Promotion Policies ───────────────────────────────────────────────────

    async def get_promotion_policy(
        self,
        session: AsyncSession,
        policy_id: str,
        tenant_id: str | None = None,
    ) -> PromotionPolicyRecord | None:
        """Fetch a specific promotion policy by ID."""
        stmt = sa.select(LLMOpsPromotionPolicyModel).where(
            LLMOpsPromotionPolicyModel.id == uuid.UUID(policy_id)
        )
        if tenant_id:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsPromotionPolicyModel.tenant_id == uuid.UUID(tenant_id),
                    LLMOpsPromotionPolicyModel.scope == "GLOBAL",
                )
            )
        model = (await session.execute(stmt)).scalar_one_or_none()
        return self._to_policy_record(model) if model else None

    async def get_effective_policy(
        self,
        session: AsyncSession,
        artifact_type: ArtifactType,
        scope: ScopeType,
        tenant_id: str | None = None,
    ) -> PromotionPolicyRecord | None:
        """Fetch the most specific active policy for an artifact type and scope."""
        stmt = sa.select(LLMOpsPromotionPolicyModel).where(
            LLMOpsPromotionPolicyModel.artifact_type == artifact_type.value,
            LLMOpsPromotionPolicyModel.enabled.is_(True),
        )
        if scope == ScopeType.TENANT and tenant_id:
            stmt = stmt.where(
                LLMOpsPromotionPolicyModel.scope == "TENANT",
                LLMOpsPromotionPolicyModel.tenant_id == uuid.UUID(tenant_id),
            )
        else:
            stmt = stmt.where(LLMOpsPromotionPolicyModel.scope == "GLOBAL")

        stmt = stmt.order_by(LLMOpsPromotionPolicyModel.created_at.desc())
        model = (await session.execute(stmt)).scalars().first()
        return self._to_policy_record(model) if model else None

    async def upsert_promotion_policy(
        self,
        session: AsyncSession,
        policy: PromotionPolicyRecord,
    ) -> PromotionPolicyRecord:
        """Create or update a promotion policy."""
        pid = uuid.UUID(policy.policy_id) if policy.policy_id else uuid.uuid4()
        t_id = uuid.UUID(policy.tenant_id) if policy.tenant_id else None

        stmt = pg_insert(LLMOpsPromotionPolicyModel).values(
            id=pid,
            name=policy.name,
            description=policy.description,
            scope=policy.scope.value,
            tenant_id=t_id,
            artifact_type=policy.artifact_type.value,
            approval_mode=policy.approval_mode.value,
            require_evaluation=policy.require_evaluation,
            require_gate_pass=policy.require_gate_pass,
            disallow_insufficient_data=policy.disallow_insufficient_data,
            max_quality_regression_pct=policy.max_quality_regression_pct,
            require_two_person_separation=policy.require_two_person_separation,
            enabled=policy.enabled,
        )
        stmt = stmt.on_conflict_do_update(
            index_elements=[LLMOpsPromotionPolicyModel.id],
            set_={
                "name": stmt.excluded.name,
                "description": stmt.excluded.description,
                "approval_mode": stmt.excluded.approval_mode,
                "require_evaluation": stmt.excluded.require_evaluation,
                "require_gate_pass": stmt.excluded.require_gate_pass,
                "disallow_insufficient_data": stmt.excluded.disallow_insufficient_data,
                "max_quality_regression_pct": stmt.excluded.max_quality_regression_pct,
                "require_two_person_separation": stmt.excluded.require_two_person_separation,
                "enabled": stmt.excluded.enabled,
                "updated_at": sa.func.now(),
            },
        )
        await session.execute(stmt)
        return policy

    # ─── Promotion Requests ───────────────────────────────────────────────────

    async def create_promotion_request(
        self,
        session: AsyncSession,
        request: PromotionRequestRecord,
    ) -> PromotionRequestRecord:
        """Create a promotion request with idempotency protection."""
        req_id = uuid.UUID(request.promotion_id)
        pol_id = uuid.UUID(request.policy_id) if request.policy_id else None
        t_id = uuid.UUID(request.tenant_id) if request.tenant_id else None

        # Build details JSON with evidence snapshot
        details = dict(request.details_json)
        if request.evidence:
            details["evidence"] = request.evidence.model_dump(mode="json")

        model = LLMOpsPromotionRequestModel(
            id=req_id,
            policy_id=pol_id,
            artifact_type=request.artifact_type.value,
            artifact_id=request.artifact_id,
            candidate_version=request.candidate_version,
            scope=request.scope.value,
            tenant_id=t_id,
            evaluation_run_id=request.evaluation_run_id,
            requested_by=request.requested_by,
            reason=request.reason,
            status=request.status.value,
            idempotency_key=request.idempotency_key,
            evidence_fingerprint=request.evidence_fingerprint,
            details_json=details,
            requested_at=request.requested_at,
            updated_at=request.updated_at,
        )
        session.add(model)
        await session.flush()
        return request

    async def get_promotion_request(
        self,
        session: AsyncSession,
        promotion_id: str,
        tenant_id: str | None = None,
        for_update: bool = False,
    ) -> PromotionRequestRecord | None:
        """Get promotion request by ID with optional tenant filtering and row locking."""
        stmt = sa.select(LLMOpsPromotionRequestModel).where(
            LLMOpsPromotionRequestModel.id == uuid.UUID(promotion_id)
        )
        if tenant_id:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsPromotionRequestModel.tenant_id == uuid.UUID(tenant_id),
                    LLMOpsPromotionRequestModel.scope == "GLOBAL",
                )
            )
        if for_update:
            stmt = stmt.with_for_update()

        model = (await session.execute(stmt)).scalar_one_or_none()
        return self._to_request_record(model) if model else None

    async def get_promotion_by_idempotency_key(
        self,
        session: AsyncSession,
        idempotency_key: str,
    ) -> PromotionRequestRecord | None:
        """Retrieve existing promotion request by idempotency key."""
        stmt = sa.select(LLMOpsPromotionRequestModel).where(
            LLMOpsPromotionRequestModel.idempotency_key == idempotency_key
        )
        model = (await session.execute(stmt)).scalar_one_or_none()
        return self._to_request_record(model) if model else None

    async def list_promotion_requests(
        self,
        session: AsyncSession,
        tenant_id: str | None = None,
        artifact_type: ArtifactType | None = None,
        status: PromotionStatus | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[PromotionRequestRecord]:
        """List promotion requests with parameterized filters and tenant scoping."""
        stmt = sa.select(LLMOpsPromotionRequestModel)
        if tenant_id:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsPromotionRequestModel.tenant_id == uuid.UUID(tenant_id),
                    LLMOpsPromotionRequestModel.scope == "GLOBAL",
                )
            )
        else:
            stmt = stmt.where(LLMOpsPromotionRequestModel.tenant_id.is_(None))

        if artifact_type:
            stmt = stmt.where(LLMOpsPromotionRequestModel.artifact_type == artifact_type.value)
        if status:
            stmt = stmt.where(LLMOpsPromotionRequestModel.status == status.value)

        stmt = (
            stmt.order_by(LLMOpsPromotionRequestModel.requested_at.desc())
            .limit(limit)
            .offset(offset)
        )
        models = (await session.execute(stmt)).scalars().all()
        return [self._to_request_record(m) for m in models]

    async def update_promotion_request_status(
        self,
        session: AsyncSession,
        promotion_id: str,
        status: PromotionStatus,
        details_json: dict[str, Any] | None = None,
    ) -> PromotionRequestRecord:
        """Atomically transition promotion request status."""
        stmt = (
            sa.select(LLMOpsPromotionRequestModel)
            .where(LLMOpsPromotionRequestModel.id == uuid.UUID(promotion_id))
            .with_for_update()
        )
        model = (await session.execute(stmt)).scalar_one_or_none()
        if not model:
            msg = f"Promotion request '{promotion_id}' not found."
            raise NotFoundError(msg)

        model.status = status.value
        model.updated_at = datetime.now(UTC)
        if details_json is not None:
            updated_details = dict(model.details_json)
            updated_details.update(details_json)
            model.details_json = updated_details

        await session.flush()
        return self._to_request_record(model)

    # ─── Promotion Approvals ──────────────────────────────────────────────────

    async def add_promotion_approval(
        self,
        session: AsyncSession,
        approval: PromotionApprovalRecord,
    ) -> PromotionApprovalRecord:
        """Add an approval decision to a promotion request."""
        model = LLMOpsPromotionApprovalModel(
            id=uuid.UUID(approval.approval_id),
            promotion_id=uuid.UUID(approval.promotion_id),
            approver_id=approval.approver_id,
            decision=approval.decision.value,
            reason=approval.reason,
            approved_at=approval.approved_at,
            details_json=approval.details_json,
        )
        session.add(model)
        await session.flush()
        return approval

    async def list_promotion_approvals(
        self,
        session: AsyncSession,
        promotion_id: str,
    ) -> list[PromotionApprovalRecord]:
        """List all approvals recorded for a promotion request."""
        stmt = (
            sa.select(LLMOpsPromotionApprovalModel)
            .where(LLMOpsPromotionApprovalModel.promotion_id == uuid.UUID(promotion_id))
            .order_by(LLMOpsPromotionApprovalModel.approved_at.asc())
        )
        models = (await session.execute(stmt)).scalars().all()
        return [
            PromotionApprovalRecord(
                approval_id=str(m.id),
                promotion_id=str(m.promotion_id),
                approver_id=m.approver_id,
                decision=ApprovalDecision(m.decision),
                reason=m.reason,
                approved_at=m.approved_at,
                details_json=m.details_json,
            )
            for m in models
        ]

    # ─── Rollback Requests ────────────────────────────────────────────────────

    async def create_rollback_request(
        self,
        session: AsyncSession,
        rollback: RollbackRequestRecord,
    ) -> RollbackRequestRecord:
        """Create a rollback execution request."""
        r_id = uuid.UUID(rollback.rollback_id)
        t_id = uuid.UUID(rollback.tenant_id) if rollback.tenant_id else None

        model = LLMOpsRollbackRequestModel(
            id=r_id,
            artifact_type=rollback.artifact_type.value,
            artifact_id=rollback.artifact_id,
            current_version=rollback.current_version,
            target_version=rollback.target_version,
            scope=rollback.scope.value,
            tenant_id=t_id,
            reason=rollback.reason,
            requested_by=rollback.requested_by,
            approved_by=rollback.approved_by,
            status=rollback.status.value,
            details_json=rollback.details_json,
            created_at=rollback.created_at,
            completed_at=rollback.completed_at,
        )
        session.add(model)
        await session.flush()
        return rollback

    async def get_rollback_request(
        self,
        session: AsyncSession,
        rollback_id: str,
        tenant_id: str | None = None,
    ) -> RollbackRequestRecord | None:
        """Get rollback request by ID with tenant scoping."""
        stmt = sa.select(LLMOpsRollbackRequestModel).where(
            LLMOpsRollbackRequestModel.id == uuid.UUID(rollback_id)
        )
        if tenant_id:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsRollbackRequestModel.tenant_id == uuid.UUID(tenant_id),
                    LLMOpsRollbackRequestModel.scope == "GLOBAL",
                )
            )
        model = (await session.execute(stmt)).scalar_one_or_none()
        return self._to_rollback_record(model) if model else None

    async def list_rollback_requests(
        self,
        session: AsyncSession,
        tenant_id: str | None = None,
        artifact_type: ArtifactType | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[RollbackRequestRecord]:
        """List rollback requests with tenant isolation."""
        stmt = sa.select(LLMOpsRollbackRequestModel)
        if tenant_id:
            stmt = stmt.where(
                sa.or_(
                    LLMOpsRollbackRequestModel.tenant_id == uuid.UUID(tenant_id),
                    LLMOpsRollbackRequestModel.scope == "GLOBAL",
                )
            )
        else:
            stmt = stmt.where(LLMOpsRollbackRequestModel.tenant_id.is_(None))

        if artifact_type:
            stmt = stmt.where(LLMOpsRollbackRequestModel.artifact_type == artifact_type.value)

        stmt = (
            stmt.order_by(LLMOpsRollbackRequestModel.created_at.desc()).limit(limit).offset(offset)
        )
        models = (await session.execute(stmt)).scalars().all()
        return [self._to_rollback_record(m) for m in models]

    async def update_rollback_request_status(
        self,
        session: AsyncSession,
        rollback_id: str,
        status: RollbackStatus,
        completed_at: datetime | None = None,
        details_json: dict[str, Any] | None = None,
    ) -> RollbackRequestRecord:
        """Atomically transition rollback request status."""
        stmt = (
            sa.select(LLMOpsRollbackRequestModel)
            .where(LLMOpsRollbackRequestModel.id == uuid.UUID(rollback_id))
            .with_for_update()
        )
        model = (await session.execute(stmt)).scalar_one_or_none()
        if not model:
            msg = f"Rollback request '{rollback_id}' not found."
            raise NotFoundError(msg)

        model.status = status.value
        if completed_at:
            model.completed_at = completed_at
        if details_json is not None:
            updated_details = dict(model.details_json)
            updated_details.update(details_json)
            model.details_json = updated_details

        await session.flush()
        return self._to_rollback_record(model)

    # ─── Audit Trail ──────────────────────────────────────────────────────────

    async def record_audit_event(
        self,
        session: AsyncSession,
        event: PromotionAuditEventRecord,
    ) -> PromotionAuditEventRecord:
        """Persist an immutable audit log record."""
        promo_id = uuid.UUID(event.promotion_id) if event.promotion_id else None
        roll_id = uuid.UUID(event.rollback_id) if event.rollback_id else None
        t_id = uuid.UUID(event.tenant_id) if event.tenant_id else None

        model = LLMOpsPromotionAuditEventModel(
            id=uuid.UUID(event.audit_id),
            event_type=event.event_type,
            promotion_id=promo_id,
            rollback_id=roll_id,
            artifact_type=event.artifact_type,
            artifact_id=event.artifact_id,
            actor=event.actor,
            scope=event.scope,
            tenant_id=t_id,
            decision=event.decision,
            reason=event.reason,
            details_json=event.details_json,
            timestamp=event.timestamp,
        )
        session.add(model)
        await session.flush()
        return event

    # ─── Serialization Helpers ────────────────────────────────────────────────

    def _to_policy_record(self, m: LLMOpsPromotionPolicyModel) -> PromotionPolicyRecord:
        return PromotionPolicyRecord(
            policy_id=str(m.id),
            name=m.name,
            description=m.description,
            scope=ScopeType(m.scope),
            tenant_id=str(m.tenant_id) if m.tenant_id else None,
            artifact_type=ArtifactType(m.artifact_type),
            approval_mode=ApprovalMode(m.approval_mode),
            require_evaluation=m.require_evaluation,
            require_gate_pass=m.require_gate_pass,
            disallow_insufficient_data=m.disallow_insufficient_data,
            max_quality_regression_pct=m.max_quality_regression_pct,
            require_two_person_separation=m.require_two_person_separation,
            enabled=m.enabled,
            created_at=m.created_at,
            updated_at=m.updated_at,
        )

    def _to_request_record(self, m: LLMOpsPromotionRequestModel) -> PromotionRequestRecord:
        evidence_dict = m.details_json.get("evidence")
        evidence = PromotionEvidenceRecord.model_validate(evidence_dict) if evidence_dict else None

        return PromotionRequestRecord(
            promotion_id=str(m.id),
            policy_id=str(m.policy_id) if m.policy_id else None,
            artifact_type=ArtifactType(m.artifact_type),
            artifact_id=m.artifact_id,
            candidate_version=m.candidate_version,
            scope=ScopeType(m.scope),
            tenant_id=str(m.tenant_id) if m.tenant_id else None,
            evaluation_run_id=m.evaluation_run_id,
            requested_by=m.requested_by,
            reason=m.reason,
            status=PromotionStatus(m.status),
            idempotency_key=m.idempotency_key,
            evidence=evidence,
            evidence_fingerprint=m.evidence_fingerprint,
            details_json=m.details_json,
            requested_at=m.requested_at,
            updated_at=m.updated_at,
        )

    def _to_rollback_record(self, m: LLMOpsRollbackRequestModel) -> RollbackRequestRecord:
        return RollbackRequestRecord(
            rollback_id=str(m.id),
            artifact_type=ArtifactType(m.artifact_type),
            artifact_id=m.artifact_id,
            current_version=m.current_version,
            target_version=m.target_version,
            scope=ScopeType(m.scope),
            tenant_id=str(m.tenant_id) if m.tenant_id else None,
            reason=m.reason,
            requested_by=m.requested_by,
            approved_by=m.approved_by,
            status=RollbackStatus(m.status),
            details_json=m.details_json,
            created_at=m.created_at,
            completed_at=m.completed_at,
        )
