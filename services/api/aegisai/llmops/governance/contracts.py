"""
AegisAI — LLMOps Phase 7.7 Promotion and Rollback Governance Contracts

Defines domain contracts, enums, evidence fingerprint hashing, and state machines for
governed artifact promotion and rollback.
"""

from __future__ import annotations

import hashlib
import json
import uuid
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from aegisai.llmops.evals.contracts import GateDecision
from aegisai.llmops.registry.contracts import ScopeType


class ArtifactType(StrEnum):
    """Supported versioned registry artifact categories."""

    MODEL = "model"
    PROMPT = "prompt"
    RETRIEVAL_CONFIG = "retrieval_config"
    GUARDRAIL_POLICY = "guardrail_policy"


class PromotionStatus(StrEnum):
    """Lifecycle states for a governed promotion request."""

    REQUESTED = "REQUESTED"
    VALIDATING = "VALIDATING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    ACTIVATED = "ACTIVATED"
    CANCELLED = "CANCELLED"


class ApprovalMode(StrEnum):
    """Policy-defined approval enforcement modes."""

    SINGLE_APPROVER = "SINGLE_APPROVER"
    DUAL_APPROVAL = "DUAL_APPROVAL"


class ApprovalDecision(StrEnum):
    """Decision submitted by an authorized reviewer."""

    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class RollbackStatus(StrEnum):
    """Lifecycle states for a governed rollback execution."""

    REQUESTED = "REQUESTED"
    ACTIVATED = "ACTIVATED"
    REJECTED = "REJECTED"
    FAILED = "FAILED"


# ─── State Machine Transitions ────────────────────────────────────────────────

PROMOTION_TRANSITIONS: dict[PromotionStatus, set[PromotionStatus]] = {
    PromotionStatus.REQUESTED: {
        PromotionStatus.VALIDATING,
        PromotionStatus.APPROVED,
        PromotionStatus.REJECTED,
        PromotionStatus.CANCELLED,
    },
    PromotionStatus.VALIDATING: {
        PromotionStatus.APPROVED,
        PromotionStatus.REJECTED,
        PromotionStatus.CANCELLED,
    },
    PromotionStatus.APPROVED: {
        PromotionStatus.ACTIVATED,
        PromotionStatus.CANCELLED,
    },
    PromotionStatus.REJECTED: set(),  # Terminal
    PromotionStatus.ACTIVATED: set(),  # Terminal
    PromotionStatus.CANCELLED: set(),  # Terminal
}

ROLLBACK_TRANSITIONS: dict[RollbackStatus, set[RollbackStatus]] = {
    RollbackStatus.REQUESTED: {
        RollbackStatus.ACTIVATED,
        RollbackStatus.REJECTED,
        RollbackStatus.FAILED,
    },
    RollbackStatus.ACTIVATED: set(),  # Terminal
    RollbackStatus.REJECTED: set(),  # Terminal
    RollbackStatus.FAILED: set(),  # Terminal
}


def is_legal_promotion_transition(from_status: PromotionStatus, to_status: PromotionStatus) -> bool:
    """Validate if promotion state machine transition is legally permitted."""
    if from_status == to_status:
        return True
    return to_status in PROMOTION_TRANSITIONS.get(from_status, set())


def is_legal_rollback_transition(from_status: RollbackStatus, to_status: RollbackStatus) -> bool:
    """Validate if rollback state machine transition is legally permitted."""
    if from_status == to_status:
        return True
    return to_status in ROLLBACK_TRANSITIONS.get(from_status, set())


# ─── Evidence Fingerprinting ──────────────────────────────────────────────────


def compute_evidence_fingerprint(
    candidate_artifact_checksum: str,
    configuration_checksum: str,
    evaluation_run_id: str,
    dataset_checksum: str,
    gate_policy_checksum: str,
    runtime_commit_sha: str,
) -> str:
    """Compute deterministic SHA-256 fingerprint over the immutable evidence manifest."""
    payload = {
        "candidate_artifact_checksum": candidate_artifact_checksum,
        "configuration_checksum": configuration_checksum,
        "dataset_checksum": dataset_checksum,
        "evaluation_run_id": evaluation_run_id,
        "gate_policy_checksum": gate_policy_checksum,
        "runtime_commit_sha": runtime_commit_sha,
    }
    canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()


# ─── Domain Records ───────────────────────────────────────────────────────────


class PromotionPolicyRecord(BaseModel):
    """Configurable governance rule-set for promotion approvals."""

    model_config = ConfigDict(frozen=True)

    policy_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    name: str
    description: str = ""
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    artifact_type: ArtifactType
    approval_mode: ApprovalMode = ApprovalMode.SINGLE_APPROVER
    require_evaluation: bool = True
    require_gate_pass: bool = True
    disallow_insufficient_data: bool = True
    max_quality_regression_pct: float | None = None
    require_two_person_separation: bool = False
    enabled: bool = True
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PromotionEvidenceRecord(BaseModel):
    """Immutable evidence snapshot referenced by a promotion request."""

    model_config = ConfigDict(frozen=True)

    evaluation_run_id: str
    variant_id: str
    candidate_artifact_checksum: str
    configuration_checksum: str
    dataset_id: str
    dataset_version: str
    dataset_checksum: str
    gate_policy_id: str
    gate_policy_version: str
    gate_policy_checksum: str
    runtime_commit_sha: str
    gate_decision: GateDecision = GateDecision.PASS


class PromotionRequestRecord(BaseModel):
    """Governed artifact promotion request record."""

    model_config = ConfigDict(frozen=True)

    promotion_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    policy_id: str | None = None
    artifact_type: ArtifactType
    artifact_id: str
    candidate_version: str
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    evaluation_run_id: str | None = None
    requested_by: str
    reason: str = ""
    status: PromotionStatus = PromotionStatus.REQUESTED
    idempotency_key: str | None = None
    evidence: PromotionEvidenceRecord | None = None
    evidence_fingerprint: str = ""
    details_json: dict[str, Any] = Field(default_factory=dict)
    requested_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class PromotionApprovalRecord(BaseModel):
    """Reviewer approval decision for a promotion request."""

    model_config = ConfigDict(frozen=True)

    approval_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    promotion_id: str
    approver_id: str
    decision: ApprovalDecision = ApprovalDecision.APPROVED
    reason: str = ""
    approved_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    details_json: dict[str, Any] = Field(default_factory=dict)


class RollbackRequestRecord(BaseModel):
    """Governed rollback request restoring a historical immutable artifact version."""

    model_config = ConfigDict(frozen=True)

    rollback_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    artifact_type: ArtifactType
    artifact_id: str
    current_version: str
    target_version: str
    scope: ScopeType = ScopeType.GLOBAL
    tenant_id: str | None = None
    reason: str = ""
    requested_by: str
    approved_by: str | None = None
    status: RollbackStatus = RollbackStatus.REQUESTED
    details_json: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    completed_at: datetime | None = None


class PromotionAuditEventRecord(BaseModel):
    """Immutable audit trail record for promotion and rollback decisions."""

    model_config = ConfigDict(frozen=True)

    audit_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_type: str
    promotion_id: str | None = None
    rollback_id: str | None = None
    artifact_type: str
    artifact_id: str
    actor: str
    scope: str = "GLOBAL"
    tenant_id: str | None = None
    decision: str | None = None
    reason: str = ""
    details_json: dict[str, Any] = Field(default_factory=dict)
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
