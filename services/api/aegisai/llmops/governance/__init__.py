"""
AegisAI — LLMOps Phase 7.7 Governance Domain Package

Provides promotion and rollback governance controls, approval policies, evidence validation,
and atomic version activation.
"""

from __future__ import annotations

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
    compute_evidence_fingerprint,
    is_legal_promotion_transition,
    is_legal_rollback_transition,
)
from aegisai.llmops.governance.repository import LLMOpsGovernanceRepository
from aegisai.llmops.governance.service import LLMOpsGovernanceService
from aegisai.llmops.governance.validator import PromotionValidator, ValidationResult

__all__ = [
    "ApprovalDecision",
    "ApprovalMode",
    "ArtifactType",
    "LLMOpsGovernanceRepository",
    "LLMOpsGovernanceService",
    "PromotionApprovalRecord",
    "PromotionAuditEventRecord",
    "PromotionEvidenceRecord",
    "PromotionPolicyRecord",
    "PromotionRequestRecord",
    "PromotionStatus",
    "PromotionValidator",
    "RollbackRequestRecord",
    "RollbackStatus",
    "ValidationResult",
    "compute_evidence_fingerprint",
    "is_legal_promotion_transition",
    "is_legal_rollback_transition",
]
