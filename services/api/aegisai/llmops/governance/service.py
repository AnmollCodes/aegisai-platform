"""
AegisAI — LLMOps Phase 7.7 Promotion & Rollback Governance Service

Orchestrates:
- Governed promotion request creation and evidence fingerprinting
- Non-bypassable precondition and gate evaluation checks
- Single and Dual-Approval reviewer workflows
- Atomic version activation delegating to existing registry transaction semantics
- Rollback execution to restore immutable historical versions
- Multi-tenant boundary enforcement and append-only audit logging
"""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.errors import BadRequestError, ConflictError, NotFoundError
from aegisai.llmops.evals.repository import LLMOpsEvaluationRepository
from aegisai.llmops.governance.contracts import (
    ApprovalDecision,
    ApprovalMode,
    ArtifactType,
    PromotionApprovalRecord,
    PromotionAuditEventRecord,
    PromotionPolicyRecord,
    PromotionRequestRecord,
    PromotionStatus,
    RollbackRequestRecord,
    RollbackStatus,
    compute_evidence_fingerprint,
    is_legal_promotion_transition,
)
from aegisai.llmops.governance.repository import LLMOpsGovernanceRepository
from aegisai.llmops.governance.validator import PromotionValidator
from aegisai.llmops.registry.contracts import RegistryLifecycleStatus, ScopeType
from aegisai.llmops.registry.guardrails import GuardrailPolicyRegistry
from aegisai.llmops.registry.models import ModelRegistry
from aegisai.llmops.registry.prompts import PromptRegistry
from aegisai.llmops.registry.retrieval import RetrievalConfigRegistry
from aegisai.logging import get_logger

logger = get_logger(__name__)


class LLMOpsGovernanceService:
    """Service governing promotion, approval, atomic activation, and rollback."""

    def __init__(
        self,
        governance_repo: LLMOpsGovernanceRepository | None = None,
        eval_repo: LLMOpsEvaluationRepository | None = None,
        model_repo: ModelRegistry | None = None,
        prompt_repo: PromptRegistry | None = None,
        retrieval_repo: RetrievalConfigRegistry | None = None,
        guardrail_repo: GuardrailPolicyRegistry | None = None,
    ) -> None:
        self.governance_repo = governance_repo or LLMOpsGovernanceRepository()
        self.eval_repo = eval_repo or LLMOpsEvaluationRepository()
        self.model_repo = model_repo or ModelRegistry()
        self.prompt_repo = prompt_repo or PromptRegistry()
        self.retrieval_repo = retrieval_repo or RetrievalConfigRegistry()
        self.guardrail_repo = guardrail_repo or GuardrailPolicyRegistry()

    # ─── Artifact Fetch Helpers ───────────────────────────────────────────────

    async def _get_candidate_artifact(
        self,
        session: AsyncSession,
        artifact_type: ArtifactType,
        artifact_id: str,
        version: str,
        tenant_id: str | None = None,
    ) -> Any:
        """Fetch candidate version from corresponding registry repository."""
        if artifact_type == ArtifactType.MODEL:
            return await self.model_repo.get_model_version(session, artifact_id, version)
        if artifact_type == ArtifactType.PROMPT:
            return await self.prompt_repo.get_prompt_version(
                session, artifact_id, version, tenant_id=tenant_id
            )
        if artifact_type == ArtifactType.RETRIEVAL_CONFIG:
            return await self.retrieval_repo.get_config_version(
                session, artifact_id, version, tenant_id=tenant_id
            )
        if artifact_type == ArtifactType.GUARDRAIL_POLICY:
            return await self.guardrail_repo.get_policy_version(
                session, artifact_id, version, tenant_id=tenant_id
            )
        return None

    async def _get_active_artifact(
        self,
        session: AsyncSession,
        artifact_type: ArtifactType,
        artifact_id: str,
        tenant_id: str | None = None,
    ) -> Any:
        """Fetch currently active version from corresponding registry repository."""
        if artifact_type == ArtifactType.MODEL:
            return await self.model_repo.get_active_model(session, artifact_id)
        if artifact_type == ArtifactType.PROMPT:
            return await self.prompt_repo.get_active_prompt(
                session, artifact_id, tenant_id=tenant_id
            )
        if artifact_type == ArtifactType.RETRIEVAL_CONFIG:
            return await self.retrieval_repo.get_active_config(
                session, artifact_id, tenant_id=tenant_id
            )
        if artifact_type == ArtifactType.GUARDRAIL_POLICY:
            return await self.guardrail_repo.get_active_policy(
                session, artifact_id, tenant_id=tenant_id
            )
        return None

    async def _ensure_candidate_approved_for_activation(
        self,
        session: AsyncSession,
        artifact_type: ArtifactType,
        artifact_id: str,
        version: str,
        tenant_id: str | None = None,
        actor: str = "governance_system",
    ) -> None:
        """Ensure candidate version is APPROVED in registry before activation."""
        candidate = await self._get_candidate_artifact(
            session=session,
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            version=version,
            tenant_id=tenant_id,
        )
        if not candidate:
            return

        status = getattr(candidate, "status", None)
        if status == RegistryLifecycleStatus.DRAFT.value:
            if artifact_type == ArtifactType.MODEL:
                await self.model_repo.transition_status(
                    session, artifact_id, version, RegistryLifecycleStatus.EVALUATING, actor=actor
                )
                await self.model_repo.transition_status(
                    session, artifact_id, version, RegistryLifecycleStatus.APPROVED, actor=actor
                )
            elif artifact_type == ArtifactType.PROMPT:
                await self.prompt_repo.transition_status(
                    session,
                    artifact_id,
                    version,
                    RegistryLifecycleStatus.EVALUATING,
                    tenant_id=tenant_id,
                    actor=actor,
                )
                await self.prompt_repo.transition_status(
                    session,
                    artifact_id,
                    version,
                    RegistryLifecycleStatus.APPROVED,
                    tenant_id=tenant_id,
                    actor=actor,
                )
            elif artifact_type == ArtifactType.RETRIEVAL_CONFIG:
                await self.retrieval_repo.transition_status(
                    session,
                    artifact_id,
                    version,
                    RegistryLifecycleStatus.EVALUATING,
                    tenant_id=tenant_id,
                    actor=actor,
                )
                await self.retrieval_repo.transition_status(
                    session,
                    artifact_id,
                    version,
                    RegistryLifecycleStatus.APPROVED,
                    tenant_id=tenant_id,
                    actor=actor,
                )
            elif artifact_type == ArtifactType.GUARDRAIL_POLICY:
                await self.guardrail_repo.transition_status(
                    session,
                    artifact_id,
                    version,
                    RegistryLifecycleStatus.EVALUATING,
                    tenant_id=tenant_id,
                    actor=actor,
                )
                await self.guardrail_repo.transition_status(
                    session,
                    artifact_id,
                    version,
                    RegistryLifecycleStatus.APPROVED,
                    tenant_id=tenant_id,
                    actor=actor,
                )
        elif status == RegistryLifecycleStatus.EVALUATING.value:
            if artifact_type == ArtifactType.MODEL:
                await self.model_repo.transition_status(
                    session, artifact_id, version, RegistryLifecycleStatus.APPROVED, actor=actor
                )
            elif artifact_type == ArtifactType.PROMPT:
                await self.prompt_repo.transition_status(
                    session,
                    artifact_id,
                    version,
                    RegistryLifecycleStatus.APPROVED,
                    tenant_id=tenant_id,
                    actor=actor,
                )
            elif artifact_type == ArtifactType.RETRIEVAL_CONFIG:
                await self.retrieval_repo.transition_status(
                    session,
                    artifact_id,
                    version,
                    RegistryLifecycleStatus.APPROVED,
                    tenant_id=tenant_id,
                    actor=actor,
                )
            elif artifact_type == ArtifactType.GUARDRAIL_POLICY:
                await self.guardrail_repo.transition_status(
                    session,
                    artifact_id,
                    version,
                    RegistryLifecycleStatus.APPROVED,
                    tenant_id=tenant_id,
                    actor=actor,
                )

    async def _activate_artifact(
        self,
        session: AsyncSession,
        artifact_type: ArtifactType,
        artifact_id: str,
        version: str,
        tenant_id: str | None = None,
        actor: str = "governance_system",
        reason: str = "Promoted via LLMOps governance",
    ) -> Any:
        """Transactionally activate version via underlying registry repository."""
        await self._ensure_candidate_approved_for_activation(
            session=session,
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            version=version,
            tenant_id=tenant_id,
            actor=actor,
        )

        if artifact_type == ArtifactType.MODEL:
            return await self.model_repo.activate_model(
                session=session,
                model_id=artifact_id,
                version=version,
                actor=actor,
                reason=reason,
            )
        if artifact_type == ArtifactType.PROMPT:
            return await self.prompt_repo.activate_prompt(
                session=session,
                prompt_id=artifact_id,
                version=version,
                tenant_id=tenant_id,
                actor=actor,
                reason=reason,
            )
        if artifact_type == ArtifactType.RETRIEVAL_CONFIG:
            return await self.retrieval_repo.activate_config(
                session=session,
                config_id=artifact_id,
                version=version,
                tenant_id=tenant_id,
                actor=actor,
                reason=reason,
            )
        if artifact_type == ArtifactType.GUARDRAIL_POLICY:
            return await self.guardrail_repo.activate_policy(
                session=session,
                policy_id=artifact_id,
                version=version,
                tenant_id=tenant_id,
                actor=actor,
                reason=reason,
            )
        msg = f"Unsupported artifact type '{artifact_type.value}' for activation."
        raise BadRequestError(msg)

    # ─── Promotion Workflows ──────────────────────────────────────────────────

    async def request_promotion(
        self,
        session: AsyncSession,
        artifact_type: ArtifactType,
        artifact_id: str,
        candidate_version: str,
        scope: ScopeType,
        tenant_id: str | None,
        evaluation_run_id: str | None,
        reason: str,
        identity: AuthenticatedIdentity,
        idempotency_key: str | None = None,
        policy_id: str | None = None,
    ) -> PromotionRequestRecord:
        """Submit a governed promotion request with validation and fingerprinting."""
        # 1. Authorize Requester
        PromotionValidator.validate_authorization(
            identity, scope, tenant_id, action="request promotion for"
        )

        # 2. Check Idempotency
        if idempotency_key:
            existing = await self.governance_repo.get_promotion_by_idempotency_key(
                session, idempotency_key
            )
            if existing:
                # If existing request matches parameters, return idempotent response
                if (
                    existing.artifact_type == artifact_type
                    and existing.artifact_id == artifact_id
                    and existing.candidate_version == candidate_version
                    and existing.scope == scope
                    and existing.tenant_id == tenant_id
                ):
                    return existing
                msg = (
                    f"Conflicting promotion request already exists with "
                    f"idempotency key '{idempotency_key}'."
                )
                raise ConflictError(msg)

        # 3. Resolve Policy
        policy: PromotionPolicyRecord | None = None
        if policy_id:
            policy = await self.governance_repo.get_promotion_policy(
                session, policy_id, tenant_id=tenant_id
            )
            if not policy:
                msg = f"Promotion policy '{policy_id}' not found."
                raise NotFoundError(msg)
        else:
            policy = await self.governance_repo.get_effective_policy(
                session, artifact_type, scope, tenant_id=tenant_id
            )

        # 4. Fetch Candidate Artifact & Evaluation Run
        candidate_artifact = await self._get_candidate_artifact(
            session=session,
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            version=candidate_version,
            tenant_id=tenant_id,
        )
        if not candidate_artifact:
            msg = (
                f"{artifact_type.value.capitalize()} '{artifact_id}' "
                f"version '{candidate_version}' not found."
            )
            raise NotFoundError(msg)

        eval_run = None
        if evaluation_run_id:
            eval_run = await self.eval_repo.get_evaluation_run(session, evaluation_run_id)
            if not eval_run:
                msg = f"Evaluation run '{evaluation_run_id}' not found."
                raise NotFoundError(msg)

        # 5. Validate Preconditions & Extract Evidence
        evidence = PromotionValidator.validate_promotion_preconditions(
            candidate_artifact=candidate_artifact,
            evaluation_run=eval_run,
            policy=policy,
            scope=scope,
            tenant_id=tenant_id,
        )

        # 6. Compute Evidence Fingerprint
        fingerprint = compute_evidence_fingerprint(
            candidate_artifact_checksum=evidence.candidate_artifact_checksum,
            configuration_checksum=evidence.configuration_checksum,
            evaluation_run_id=evidence.evaluation_run_id,
            dataset_checksum=evidence.dataset_checksum,
            gate_policy_checksum=evidence.gate_policy_checksum,
            runtime_commit_sha=evidence.runtime_commit_sha,
        )

        now = datetime.now(UTC)
        promotion_record = PromotionRequestRecord(
            promotion_id=str(uuid.uuid4()),
            policy_id=policy.policy_id if policy else None,
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            candidate_version=candidate_version,
            scope=scope,
            tenant_id=tenant_id,
            evaluation_run_id=evaluation_run_id,
            requested_by=identity.user_id,
            reason=reason,
            status=PromotionStatus.REQUESTED,
            idempotency_key=idempotency_key,
            evidence=evidence,
            evidence_fingerprint=fingerprint,
            details_json={
                "requester_roles": identity.roles,
                "evidence": evidence.model_dump(mode="json"),
            },
            requested_at=now,
            updated_at=now,
        )

        saved = await self.governance_repo.create_promotion_request(session, promotion_record)

        # Record Audit Event
        await self.governance_repo.record_audit_event(
            session=session,
            event=PromotionAuditEventRecord(
                event_type="promotion_requested",
                promotion_id=saved.promotion_id,
                artifact_type=artifact_type.value,
                artifact_id=artifact_id,
                actor=identity.user_id,
                scope=scope.value,
                tenant_id=tenant_id,
                reason=reason,
                details_json={"evidence_fingerprint": fingerprint},
            ),
        )

        logger.info(
            "llmops_promotion_requested",
            promotion_id=saved.promotion_id,
            artifact_type=artifact_type.value,
            artifact_id=artifact_id,
            version=candidate_version,
            requester=identity.user_id,
        )
        return saved

    async def approve_promotion(
        self,
        session: AsyncSession,
        promotion_id: str,
        identity: AuthenticatedIdentity,
        decision: ApprovalDecision = ApprovalDecision.APPROVED,
        reason: str = "",
    ) -> PromotionRequestRecord:
        """Process reviewer decision, enforce approval policies, and trigger activation."""
        # 1. Lock and fetch promotion request
        request = await self.governance_repo.get_promotion_request(
            session=session,
            promotion_id=promotion_id,
            for_update=True,
        )
        if not request:
            msg = f"Promotion request '{promotion_id}' not found."
            raise NotFoundError(msg)

        # 2. Authorize Reviewer
        PromotionValidator.validate_authorization(
            identity=identity,
            scope=request.scope,
            tenant_id=request.tenant_id,
            action="review promotion for",
        )

        # 3. State Check
        if request.status in (
            PromotionStatus.REJECTED,
            PromotionStatus.ACTIVATED,
            PromotionStatus.CANCELLED,
        ):
            msg = (
                f"Promotion request '{promotion_id}' is in terminal status "
                f"'{request.status.value}' and cannot be reviewed."
            )
            raise BadRequestError(msg)

        # 4. Resolve Policy
        policy: PromotionPolicyRecord | None = None
        if request.policy_id:
            policy = await self.governance_repo.get_promotion_policy(
                session, request.policy_id, tenant_id=request.tenant_id
            )
        else:
            policy = await self.governance_repo.get_effective_policy(
                session, request.artifact_type, request.scope, tenant_id=request.tenant_id
            )

        # 5. Check Two-Person Separation / Dual Approval rules
        require_separation = policy.require_two_person_separation if policy else False
        approval_mode = policy.approval_mode if policy else ApprovalMode.SINGLE_APPROVER

        if (
            require_separation or approval_mode == ApprovalMode.DUAL_APPROVAL
        ) and identity.user_id == request.requested_by:
            msg = (
                "Self-approval is forbidden: Two-person approval policy requires "
                "a reviewer distinct from the requester."
            )
            raise BadRequestError(msg)

        # Check existing approvals
        existing_approvals = await self.governance_repo.list_promotion_approvals(
            session, promotion_id
        )
        for app in existing_approvals:
            if app.approver_id == identity.user_id:
                msg = (
                    f"Reviewer '{identity.user_id}' has already submitted an "
                    "approval decision for this request."
                )
                raise ConflictError(msg)

        # 6. Record Approval Record
        approval_record = PromotionApprovalRecord(
            approval_id=str(uuid.uuid4()),
            promotion_id=promotion_id,
            approver_id=identity.user_id,
            decision=decision,
            reason=reason,
            approved_at=datetime.now(UTC),
            details_json={"reviewer_roles": identity.roles},
        )
        await self.governance_repo.add_promotion_approval(session, approval_record)

        # 7. Handle Rejection
        if decision == ApprovalDecision.REJECTED:
            updated = await self.governance_repo.update_promotion_request_status(
                session=session,
                promotion_id=promotion_id,
                status=PromotionStatus.REJECTED,
                details_json={"rejection_reason": reason, "rejected_by": identity.user_id},
            )
            await self.governance_repo.record_audit_event(
                session=session,
                event=PromotionAuditEventRecord(
                    event_type="promotion_rejected",
                    promotion_id=promotion_id,
                    artifact_type=request.artifact_type.value,
                    artifact_id=request.artifact_id,
                    actor=identity.user_id,
                    scope=request.scope.value,
                    tenant_id=request.tenant_id,
                    decision="REJECTED",
                    reason=reason,
                ),
            )
            logger.info(
                "llmops_promotion_rejected", promotion_id=promotion_id, reviewer=identity.user_id
            )
            return updated

        # 8. Handle Approval
        total_approved = (
            len([a for a in existing_approvals if a.decision == ApprovalDecision.APPROVED]) + 1
        )
        required_approvals = 2 if approval_mode == ApprovalMode.DUAL_APPROVAL else 1

        if total_approved < required_approvals:
            # First approval in dual-approval mode
            updated = await self.governance_repo.update_promotion_request_status(
                session=session,
                promotion_id=promotion_id,
                status=PromotionStatus.APPROVED,
                details_json={
                    "approvals_count": total_approved,
                    "required_approvals": required_approvals,
                },
            )
            await self.governance_repo.record_audit_event(
                session=session,
                event=PromotionAuditEventRecord(
                    event_type="promotion_approved_partial",
                    promotion_id=promotion_id,
                    artifact_type=request.artifact_type.value,
                    artifact_id=request.artifact_id,
                    actor=identity.user_id,
                    scope=request.scope.value,
                    tenant_id=request.tenant_id,
                    decision="APPROVED",
                    reason=reason,
                ),
            )
            return updated

        # 9. Sufficient Approvals -> Execute Atomic Activation!
        await self._activate_artifact(
            session=session,
            artifact_type=request.artifact_type,
            artifact_id=request.artifact_id,
            version=request.candidate_version,
            tenant_id=request.tenant_id,
            actor=identity.user_id,
            reason=f"Promotion approved ({request.promotion_id}): {reason}",
        )

        updated = await self.governance_repo.update_promotion_request_status(
            session=session,
            promotion_id=promotion_id,
            status=PromotionStatus.ACTIVATED,
            details_json={
                "activated_at": datetime.now(UTC).isoformat(),
                "activated_by": identity.user_id,
                "approvals_count": total_approved,
            },
        )

        await self.governance_repo.record_audit_event(
            session=session,
            event=PromotionAuditEventRecord(
                event_type="promotion_activated",
                promotion_id=promotion_id,
                artifact_type=request.artifact_type.value,
                artifact_id=request.artifact_id,
                actor=identity.user_id,
                scope=request.scope.value,
                tenant_id=request.tenant_id,
                decision="ACTIVATED",
                reason=reason,
            ),
        )

        logger.info(
            "llmops_promotion_activated",
            promotion_id=promotion_id,
            artifact_type=request.artifact_type.value,
            artifact_id=request.artifact_id,
            version=request.candidate_version,
            activator=identity.user_id,
        )
        return updated

    async def cancel_promotion(
        self,
        session: AsyncSession,
        promotion_id: str,
        identity: AuthenticatedIdentity,
        reason: str = "",
    ) -> PromotionRequestRecord:
        """Cancel a pending promotion request."""
        request = await self.governance_repo.get_promotion_request(
            session=session,
            promotion_id=promotion_id,
            for_update=True,
        )
        if not request:
            msg = f"Promotion request '{promotion_id}' not found."
            raise NotFoundError(msg)

        # Allow requester or authorized admin
        if identity.user_id != request.requested_by:
            PromotionValidator.validate_authorization(
                identity, request.scope, request.tenant_id, action="cancel"
            )

        if not is_legal_promotion_transition(request.status, PromotionStatus.CANCELLED):
            msg = f"Cannot cancel promotion in status '{request.status.value}'."
            raise BadRequestError(msg)

        updated = await self.governance_repo.update_promotion_request_status(
            session=session,
            promotion_id=promotion_id,
            status=PromotionStatus.CANCELLED,
            details_json={"cancelled_by": identity.user_id, "cancel_reason": reason},
        )

        await self.governance_repo.record_audit_event(
            session=session,
            event=PromotionAuditEventRecord(
                event_type="promotion_cancelled",
                promotion_id=promotion_id,
                artifact_type=request.artifact_type.value,
                artifact_id=request.artifact_id,
                actor=identity.user_id,
                scope=request.scope.value,
                tenant_id=request.tenant_id,
                decision="CANCELLED",
                reason=reason,
            ),
        )
        return updated

    # ─── Rollback Workflows ───────────────────────────────────────────────────

    async def execute_rollback(
        self,
        session: AsyncSession,
        artifact_type: ArtifactType,
        artifact_id: str,
        target_version: str,
        scope: ScopeType,
        tenant_id: str | None,
        reason: str,
        identity: AuthenticatedIdentity,
    ) -> RollbackRequestRecord:
        """Transactionally restore a previously approved immutable historical artifact version."""
        # 1. Authorize Requester
        PromotionValidator.validate_authorization(
            identity, scope, tenant_id, action="execute rollback on"
        )

        # 2. Fetch Target and Active Artifacts
        target_artifact = await self._get_candidate_artifact(
            session=session,
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            version=target_version,
            tenant_id=tenant_id,
        )
        active_artifact = await self._get_active_artifact(
            session=session,
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            tenant_id=tenant_id,
        )

        current_version = getattr(active_artifact, "version", "none") if active_artifact else "none"

        # 3. Validate Rollback Preconditions
        PromotionValidator.validate_rollback_preconditions(
            target_artifact=target_artifact,
            current_active_artifact=active_artifact,
            scope=scope,
            tenant_id=tenant_id,
        )

        # 4. Create Rollback Request Record
        now = datetime.now(UTC)
        rollback_record = RollbackRequestRecord(
            rollback_id=str(uuid.uuid4()),
            artifact_type=artifact_type,
            artifact_id=artifact_id,
            current_version=current_version,
            target_version=target_version,
            scope=scope,
            tenant_id=tenant_id,
            reason=reason,
            requested_by=identity.user_id,
            approved_by=identity.user_id,
            status=RollbackStatus.REQUESTED,
            details_json={"initiator_roles": identity.roles},
            created_at=now,
        )
        await self.governance_repo.create_rollback_request(session, rollback_record)

        # 5. Execute Atomic Registry Activation (Restoring target version)
        try:
            await self._activate_artifact(
                session=session,
                artifact_type=artifact_type,
                artifact_id=artifact_id,
                version=target_version,
                tenant_id=tenant_id,
                actor=identity.user_id,
                reason=f"Rollback to v{target_version}: {reason}",
            )
        except Exception as err:
            logger.error(
                "llmops_rollback_failed",
                artifact_id=artifact_id,
                target_version=target_version,
                error=str(err),
            )
            await self.governance_repo.update_rollback_request_status(
                session=session,
                rollback_id=rollback_record.rollback_id,
                status=RollbackStatus.FAILED,
                completed_at=datetime.now(UTC),
                details_json={"error": str(err)},
            )
            raise

        # 6. Mark Rollback ACTIVATED
        completed = await self.governance_repo.update_rollback_request_status(
            session=session,
            rollback_id=rollback_record.rollback_id,
            status=RollbackStatus.ACTIVATED,
            completed_at=datetime.now(UTC),
            details_json={"restored_from": current_version, "restored_to": target_version},
        )

        # 7. Record Audit Event
        await self.governance_repo.record_audit_event(
            session=session,
            event=PromotionAuditEventRecord(
                event_type="rollback_activated",
                rollback_id=rollback_record.rollback_id,
                artifact_type=artifact_type.value,
                artifact_id=artifact_id,
                actor=identity.user_id,
                scope=scope.value,
                tenant_id=tenant_id,
                decision="ACTIVATED",
                reason=reason,
                details_json={"current_version": current_version, "target_version": target_version},
            ),
        )

        logger.info(
            "llmops_rollback_activated",
            rollback_id=rollback_record.rollback_id,
            artifact_type=artifact_type.value,
            artifact_id=artifact_id,
            previous_version=current_version,
            restored_version=target_version,
            actor=identity.user_id,
        )
        return completed
