"""
AegisAI — LLMOps Phase 7.7 Governance API Request and Response Schemas

Defines Pydantic request and response schemas for promotion requests, approvals,
and rollback execution endpoints.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aegisai.llmops.governance.contracts import (
    ApprovalDecision,
    ArtifactType,
    PromotionRequestRecord,
    RollbackRequestRecord,
)
from aegisai.llmops.registry.contracts import ScopeType


class PromotionRequestCreate(BaseModel):
    """Payload to create a new governed promotion request."""

    model_config = ConfigDict(extra="forbid")

    artifact_type: ArtifactType
    artifact_id: str = Field(..., min_length=1, max_length=128)
    candidate_version: str = Field(..., min_length=1, max_length=64)
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    evaluation_run_id: str | None = None
    reason: str = Field(default="", max_length=1000)
    idempotency_key: str | None = Field(default=None, max_length=255)
    policy_id: str | None = None


class PromotionApprovalCreate(BaseModel):
    """Payload to review and approve/reject a promotion request."""

    model_config = ConfigDict(extra="forbid")

    decision: ApprovalDecision = ApprovalDecision.APPROVED
    reason: str = Field(default="", max_length=1000)


class RollbackRequestCreate(BaseModel):
    """Payload to execute a governed rollback to a historical immutable version."""

    model_config = ConfigDict(extra="forbid")

    artifact_type: ArtifactType
    artifact_id: str = Field(..., min_length=1, max_length=128)
    target_version: str = Field(..., min_length=1, max_length=64)
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    reason: str = Field(default="", max_length=1000)


class PromotionResponseItem(BaseModel):
    """Serialized promotion request item for API consumers."""

    promotion_id: str
    policy_id: str | None = None
    artifact_type: str
    artifact_id: str
    candidate_version: str
    scope: str
    tenant_id: str | None = None
    evaluation_run_id: str | None = None
    requested_by: str
    reason: str
    status: str
    idempotency_key: str | None = None
    evidence_fingerprint: str
    requested_at: str
    updated_at: str
    details: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_record(cls, r: PromotionRequestRecord) -> PromotionResponseItem:
        return cls(
            promotion_id=r.promotion_id,
            policy_id=r.policy_id,
            artifact_type=r.artifact_type.value,
            artifact_id=r.artifact_id,
            candidate_version=r.candidate_version,
            scope=r.scope.value,
            tenant_id=r.tenant_id,
            evaluation_run_id=r.evaluation_run_id,
            requested_by=r.requested_by,
            reason=r.reason,
            status=r.status.value,
            idempotency_key=r.idempotency_key,
            evidence_fingerprint=r.evidence_fingerprint,
            requested_at=r.requested_at.isoformat(),
            updated_at=r.updated_at.isoformat(),
            details=r.details_json,
        )


class PromotionListResponse(BaseModel):
    """Paginated list of promotion requests."""

    items: list[PromotionResponseItem]
    total: int
    limit: int
    offset: int


class RollbackResponseItem(BaseModel):
    """Serialized rollback request item for API consumers."""

    rollback_id: str
    artifact_type: str
    artifact_id: str
    current_version: str
    target_version: str
    scope: str
    tenant_id: str | None = None
    reason: str
    requested_by: str
    approved_by: str | None = None
    status: str
    created_at: str
    completed_at: str | None = None
    details: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def from_record(cls, r: RollbackRequestRecord) -> RollbackResponseItem:
        return cls(
            rollback_id=r.rollback_id,
            artifact_type=r.artifact_type.value,
            artifact_id=r.artifact_id,
            current_version=r.current_version,
            target_version=r.target_version,
            scope=r.scope.value,
            tenant_id=r.tenant_id,
            reason=r.reason,
            requested_by=r.requested_by,
            approved_by=r.approved_by,
            status=r.status.value,
            created_at=r.created_at.isoformat(),
            completed_at=r.completed_at.isoformat() if r.completed_at else None,
            details=r.details_json,
        )


class RollbackListResponse(BaseModel):
    """Paginated list of rollback requests."""

    items: list[RollbackResponseItem]
    total: int
    limit: int
    offset: int


class PromotionActionResponse(BaseModel):
    """Response payload for lifecycle action execution on a promotion request."""

    promotion_id: str
    status: str
    message: str
    promotion: PromotionResponseItem
