"""
AegisAI — LLMOps Phase 7.7 Governance Contracts & State Machine Tests

Tests:
- Legal and illegal state transitions for Promotion and Rollback state machines
- Terminal state immutability (ACTIVATED, REJECTED, CANCELLED cannot be reopened)
- Evidence fingerprint calculation determinism and sensitivity
- Policy definitions and single vs dual-approval contracts
"""

from __future__ import annotations

import pytest

from aegisai.llmops.governance.contracts import (
    ApprovalMode,
    ArtifactType,
    PromotionPolicyRecord,
    PromotionStatus,
    RollbackStatus,
    compute_evidence_fingerprint,
    is_legal_promotion_transition,
    is_legal_rollback_transition,
)
from aegisai.llmops.registry.contracts import ScopeType


class TestGovernanceContracts:
    """Unit tests for Phase 7.7 governance contracts and state machines."""

    def test_promotion_state_machine_legal_transitions(self) -> None:
        """Verify legal progression through promotion lifecycle states."""
        # REQUESTED transitions
        assert (
            is_legal_promotion_transition(PromotionStatus.REQUESTED, PromotionStatus.VALIDATING)
            is True
        )
        assert (
            is_legal_promotion_transition(PromotionStatus.REQUESTED, PromotionStatus.APPROVED)
            is True
        )
        assert (
            is_legal_promotion_transition(PromotionStatus.REQUESTED, PromotionStatus.REJECTED)
            is True
        )
        assert (
            is_legal_promotion_transition(PromotionStatus.REQUESTED, PromotionStatus.CANCELLED)
            is True
        )
        assert (
            is_legal_promotion_transition(PromotionStatus.REQUESTED, PromotionStatus.ACTIVATED)
            is False
        )

        # VALIDATING transitions
        assert (
            is_legal_promotion_transition(PromotionStatus.VALIDATING, PromotionStatus.APPROVED)
            is True
        )
        assert (
            is_legal_promotion_transition(PromotionStatus.VALIDATING, PromotionStatus.REJECTED)
            is True
        )
        assert (
            is_legal_promotion_transition(PromotionStatus.VALIDATING, PromotionStatus.CANCELLED)
            is True
        )
        assert (
            is_legal_promotion_transition(PromotionStatus.VALIDATING, PromotionStatus.ACTIVATED)
            is False
        )

        # APPROVED transitions
        assert (
            is_legal_promotion_transition(PromotionStatus.APPROVED, PromotionStatus.ACTIVATED)
            is True
        )
        assert (
            is_legal_promotion_transition(PromotionStatus.APPROVED, PromotionStatus.CANCELLED)
            is True
        )
        assert (
            is_legal_promotion_transition(PromotionStatus.APPROVED, PromotionStatus.REJECTED)
            is False
        )

    def test_promotion_state_machine_terminal_states(self) -> None:
        """Verify that terminal states (ACTIVATED, REJECTED, CANCELLED) cannot transition."""
        terminal_states = [
            PromotionStatus.ACTIVATED,
            PromotionStatus.REJECTED,
            PromotionStatus.CANCELLED,
        ]
        all_targets = [
            PromotionStatus.REQUESTED,
            PromotionStatus.VALIDATING,
            PromotionStatus.APPROVED,
            PromotionStatus.ACTIVATED,
            PromotionStatus.REJECTED,
            PromotionStatus.CANCELLED,
        ]

        for term in terminal_states:
            for target in all_targets:
                if term == target:
                    assert is_legal_promotion_transition(term, target) is True
                else:
                    assert is_legal_promotion_transition(term, target) is False

    def test_rollback_state_machine_transitions(self) -> None:
        """Verify legal and terminal rollback state transitions."""
        # REQUESTED transitions
        assert (
            is_legal_rollback_transition(RollbackStatus.REQUESTED, RollbackStatus.ACTIVATED) is True
        )
        assert (
            is_legal_rollback_transition(RollbackStatus.REQUESTED, RollbackStatus.REJECTED) is True
        )
        assert is_legal_rollback_transition(RollbackStatus.REQUESTED, RollbackStatus.FAILED) is True

        # Terminal states
        for term in [RollbackStatus.ACTIVATED, RollbackStatus.REJECTED, RollbackStatus.FAILED]:
            assert is_legal_rollback_transition(term, RollbackStatus.REQUESTED) is False

    def test_evidence_fingerprint_determinism_and_sensitivity(self) -> None:
        """Verify that fingerprint is deterministic and sensitive to all evidence dimensions."""
        fp1 = compute_evidence_fingerprint(
            candidate_artifact_checksum="sha_art_1",
            configuration_checksum="sha_cfg_1",
            evaluation_run_id="run_123",
            dataset_checksum="sha_data_1",
            gate_policy_checksum="sha_gate_1",
            runtime_commit_sha="commit_abc",
        )
        fp2 = compute_evidence_fingerprint(
            candidate_artifact_checksum="sha_art_1",
            configuration_checksum="sha_cfg_1",
            evaluation_run_id="run_123",
            dataset_checksum="sha_data_1",
            gate_policy_checksum="sha_gate_1",
            runtime_commit_sha="commit_abc",
        )
        assert fp1 == fp2
        assert len(fp1) == 64

        # Alter candidate artifact checksum
        fp_diff_art = compute_evidence_fingerprint(
            candidate_artifact_checksum="sha_art_2",
            configuration_checksum="sha_cfg_1",
            evaluation_run_id="run_123",
            dataset_checksum="sha_data_1",
            gate_policy_checksum="sha_gate_1",
            runtime_commit_sha="commit_abc",
        )
        assert fp_diff_art != fp1

        # Alter runtime commit
        fp_diff_commit = compute_evidence_fingerprint(
            candidate_artifact_checksum="sha_art_1",
            configuration_checksum="sha_cfg_1",
            evaluation_run_id="run_123",
            dataset_checksum="sha_data_1",
            gate_policy_checksum="sha_gate_1",
            runtime_commit_sha="commit_def",
        )
        assert fp_diff_commit != fp1

    def test_promotion_policy_defaults_and_immutability(self) -> None:
        """Verify default policy values and frozen configuration behavior."""
        policy = PromotionPolicyRecord(
            name="Default Model Policy",
            artifact_type=ArtifactType.MODEL,
            scope=ScopeType.GLOBAL,
        )
        assert policy.approval_mode == ApprovalMode.SINGLE_APPROVER
        assert policy.require_evaluation is True
        assert policy.require_gate_pass is True
        assert policy.disallow_insufficient_data is True
        assert policy.require_two_person_separation is False

        # Verify immutability
        with pytest.raises((TypeError, ValueError)):
            policy.approval_mode = ApprovalMode.DUAL_APPROVAL  # type: ignore[misc]
