"""
AegisAI — LLMOps Phase 7.7 Governance Validator Unit Tests

Verifies:
- RBAC validation: Platform Admin, Tenant Admin, and rejection of unauthorized Members/Viewers
- Scope alignment and cross-tenant access prevention
- Precondition validation: candidate existence, immutable status, evaluation completeness
- Gate PASS enforcement and rejection of FAIL decisions
- Strict rejection of INSUFFICIENT_DATA (N < 30 sample size discipline)
- Rollback target validation (target must be DEPRECATED or APPROVED, never currently ACTIVE)
"""

from __future__ import annotations

import uuid

import pytest

from aegisai.auth.identity import AuthenticatedIdentity
from aegisai.errors import BadRequestError, ForbiddenError, NotFoundError
from aegisai.llmops.evals.contracts import (
    EvaluationMode,
    EvaluationReproducibilityManifest,
    EvaluationRunRecord,
    EvaluationRunStatus,
    GateDecision,
    VariantRole,
)
from aegisai.llmops.governance.contracts import (
    ArtifactType,
    PromotionPolicyRecord,
)
from aegisai.llmops.governance.validator import PromotionValidator
from aegisai.llmops.registry.contracts import (
    ModelArtifactRecord,
    ModelCapabilities,
    PromptArtifactRecord,
    RegistryLifecycleStatus,
    ScopeType,
)


class TestGovernanceValidator:
    """Unit tests for precondition and authorization validation."""

    def _mock_identity(
        self,
        user_id: str = "user-1",
        roles: list[str] | None = None,
        tenant_id: str | None = None,
    ) -> AuthenticatedIdentity:
        return AuthenticatedIdentity(
            user_id=user_id,
            tenant_id=tenant_id or "00000000-0000-0000-0000-000000000001",
            roles=roles or ["member"],
            issuer="https://auth.aegisai.internal",
            subject=user_id,
            claims={"role": roles[0] if roles else "member"},
        )

    def test_rbac_authorization_matrix(self) -> None:
        """Verify Platform Admin, Tenant Admin, and Member permissions."""
        platform_admin = self._mock_identity(
            roles=["admin"], tenant_id="00000000-0000-0000-0000-000000000000"
        )
        tenant_a_admin = self._mock_identity(
            roles=["admin"], tenant_id="00000000-0000-0000-0000-00000000000a"
        )
        tenant_a_member = self._mock_identity(
            roles=["member"], tenant_id="00000000-0000-0000-0000-00000000000a"
        )

        # 1. Platform Admin can promote Global and any Tenant
        PromotionValidator.validate_authorization(platform_admin, ScopeType.GLOBAL, None)
        PromotionValidator.validate_authorization(
            platform_admin, ScopeType.TENANT, "00000000-0000-0000-0000-00000000000a"
        )
        PromotionValidator.validate_authorization(
            platform_admin, ScopeType.TENANT, "00000000-0000-0000-0000-00000000000b"
        )

        # 2. Tenant Admin can promote only their own tenant
        PromotionValidator.validate_authorization(
            tenant_a_admin, ScopeType.TENANT, "00000000-0000-0000-0000-00000000000a"
        )
        with pytest.raises(ForbiddenError):
            PromotionValidator.validate_authorization(tenant_a_admin, ScopeType.GLOBAL, None)
        with pytest.raises(ForbiddenError):
            PromotionValidator.validate_authorization(
                tenant_a_admin, ScopeType.TENANT, "00000000-0000-0000-0000-00000000000b"
            )

        # 3. Regular Member is forbidden from all promotions
        with pytest.raises(ForbiddenError):
            PromotionValidator.validate_authorization(tenant_a_member, ScopeType.GLOBAL, None)
        with pytest.raises(ForbiddenError):
            PromotionValidator.validate_authorization(
                tenant_a_member, ScopeType.TENANT, "00000000-0000-0000-0000-00000000000a"
            )

    def test_promotion_preconditions_gate_decision_validation(self) -> None:
        """Verify rejection when evaluation gate decision is FAIL or INSUFFICIENT_DATA."""
        candidate = ModelArtifactRecord(
            model_id="gpt-4o",
            version="2.0.0",
            provider_name="openrouter",
            requested_model="gpt-4o",
            actual_serving_model="openai/gpt-4o",
            display_name="GPT-4o v2",
            capabilities=ModelCapabilities(),
            status=RegistryLifecycleStatus.DRAFT,
        )
        policy = PromotionPolicyRecord(
            name="Strict Model Policy",
            artifact_type=ArtifactType.MODEL,
            scope=ScopeType.GLOBAL,
            require_gate_pass=True,
            disallow_insufficient_data=True,
        )

        def make_eval_run(
            decision: GateDecision, status: EvaluationRunStatus = EvaluationRunStatus.COMPLETED
        ) -> EvaluationRunRecord:
            return EvaluationRunRecord(
                evaluation_run_id=str(uuid.uuid4()),
                experiment_id="exp-1",
                variant_id="var-1",
                dataset_id="ds-1",
                dataset_version="1.0",
                gate_policy_id="gate-1",
                gate_policy_version="1.0",
                gate_policy_checksum="sha_gate_1",
                runtime_commit_sha="commit_1",
                status=status,
                reproducibility_manifest=EvaluationReproducibilityManifest(
                    experiment_id="exp-1",
                    variant_id="var-1",
                    role=VariantRole.CANDIDATE,
                    requested_model="gpt-4o",
                    provider="openrouter",
                    prompt_version="1.0",
                    rag_config_version="1.0",
                    guardrail_policy_version="1.0",
                    runtime_commit_sha="commit_1",
                    variant_checksum="sha_cfg_1",
                    dataset_id="ds-1",
                    dataset_version="1.0",
                    dataset_checksum="sha_data_1",
                    gate_policy_id="gate-1",
                    gate_policy_version="1.0",
                    gate_policy_checksum="sha_gate_1",
                    evaluation_mode=EvaluationMode.DETERMINISTIC,
                    case_count=50,
                    passed_cases=50 if decision == GateDecision.PASS else 30,
                    failed_cases=0 if decision == GateDecision.PASS else 20,
                    skipped_cases=0,
                    gate_decision=decision,
                ),
            )

        # 1. Gate PASS -> Validates successfully
        eval_pass = make_eval_run(GateDecision.PASS)
        evidence = PromotionValidator.validate_promotion_preconditions(
            candidate_artifact=candidate,
            evaluation_run=eval_pass,
            policy=policy,
            scope=ScopeType.GLOBAL,
            tenant_id=None,
        )
        assert evidence.gate_decision == GateDecision.PASS
        assert evidence.evaluation_run_id == eval_pass.evaluation_run_id

        # 2. Gate FAIL -> Rejected with BadRequestError
        eval_fail = make_eval_run(GateDecision.FAIL)
        with pytest.raises(BadRequestError) as exc_fail:
            PromotionValidator.validate_promotion_preconditions(
                candidate_artifact=candidate,
                evaluation_run=eval_fail,
                policy=policy,
                scope=ScopeType.GLOBAL,
                tenant_id=None,
            )
        assert "does not meet the required PASS gate policy" in str(exc_fail.value)

        # 3. Gate INSUFFICIENT_DATA -> Strictly rejected
        eval_insufficient = make_eval_run(GateDecision.INSUFFICIENT_DATA)
        with pytest.raises(BadRequestError) as exc_insuf:
            PromotionValidator.validate_promotion_preconditions(
                candidate_artifact=candidate,
                evaluation_run=eval_insufficient,
                policy=policy,
                scope=ScopeType.GLOBAL,
                tenant_id=None,
            )
        assert "INSUFFICIENT_DATA" in str(exc_insuf.value)

        # 4. Incomplete evaluation run -> Rejected
        eval_running = make_eval_run(GateDecision.PASS, status=EvaluationRunStatus.RUNNING)
        with pytest.raises(BadRequestError) as exc_run:
            PromotionValidator.validate_promotion_preconditions(
                candidate_artifact=candidate,
                evaluation_run=eval_running,
                policy=policy,
                scope=ScopeType.GLOBAL,
                tenant_id=None,
            )
        assert "must be COMPLETED" in str(exc_run.value)

    def test_promotion_preconditions_scope_and_status(self) -> None:
        """Verify candidate status and scope mismatch rejections."""
        # 1. Missing candidate
        with pytest.raises(NotFoundError):
            PromotionValidator.validate_promotion_preconditions(
                candidate_artifact=None,
                evaluation_run=None,
                policy=None,
                scope=ScopeType.GLOBAL,
                tenant_id=None,
            )

        # 2. Illegal candidate status (e.g. RETIRED)
        retired_candidate = ModelArtifactRecord(
            model_id="gpt-4o",
            version="0.1.0",
            provider_name="openrouter",
            requested_model="gpt-4o",
            actual_serving_model="openai/gpt-4o",
            display_name="GPT-4o Retired",
            capabilities=ModelCapabilities(),
            status=RegistryLifecycleStatus.RETIRED,
        )
        with pytest.raises(BadRequestError) as exc_status:
            PromotionValidator.validate_promotion_preconditions(
                candidate_artifact=retired_candidate,
                evaluation_run=None,
                policy=None,
                scope=ScopeType.GLOBAL,
                tenant_id=None,
            )
        assert "Only DRAFT, EVALUATING, or APPROVED versions may be promoted" in str(
            exc_status.value
        )

        # 3. Scope mismatch (Tenant prompt requested under Global scope)
        tenant_prompt = PromptArtifactRecord(
            prompt_id="p-1",
            version="1.0.0",
            template="Hello {name}",
            scope=ScopeType.TENANT,
            tenant_id="tenant-a",
            status=RegistryLifecycleStatus.APPROVED,
            checksum="sha_prompt_1",
        )
        with pytest.raises(BadRequestError) as exc_scope:
            PromotionValidator.validate_promotion_preconditions(
                candidate_artifact=tenant_prompt,
                evaluation_run=None,
                policy=None,
                scope=ScopeType.GLOBAL,
                tenant_id=None,
            )
        assert "does not match promotion scope" in str(exc_scope.value)

    def test_rollback_preconditions_validation(self) -> None:
        """Verify rollback target validation rules."""
        # 1. Target missing -> NotFoundError
        with pytest.raises(NotFoundError):
            PromotionValidator.validate_rollback_preconditions(
                target_artifact=None,
                current_active_artifact=None,
                scope=ScopeType.GLOBAL,
                tenant_id=None,
            )

        # 2. Target currently ACTIVE -> BadRequestError
        active_target = ModelArtifactRecord(
            model_id="gpt-4o",
            version="1.0.0",
            provider_name="openrouter",
            requested_model="gpt-4o",
            actual_serving_model="openai/gpt-4o",
            display_name="GPT-4o Active",
            capabilities=ModelCapabilities(),
            status=RegistryLifecycleStatus.ACTIVE,
        )
        with pytest.raises(BadRequestError) as exc_active:
            PromotionValidator.validate_rollback_preconditions(
                target_artifact=active_target,
                current_active_artifact=active_target,
                scope=ScopeType.GLOBAL,
                tenant_id=None,
            )
        assert "already the ACTIVE production version" in str(exc_active.value)

        # 3. Target DRAFT (not previously approved/active) -> BadRequestError
        draft_target = ModelArtifactRecord(
            model_id="gpt-4o",
            version="1.0.0",
            provider_name="openrouter",
            requested_model="gpt-4o",
            actual_serving_model="openai/gpt-4o",
            display_name="GPT-4o Draft",
            capabilities=ModelCapabilities(),
            status=RegistryLifecycleStatus.DRAFT,
        )
        with pytest.raises(BadRequestError) as exc_draft:
            PromotionValidator.validate_rollback_preconditions(
                target_artifact=draft_target,
                current_active_artifact=active_target,
                scope=ScopeType.GLOBAL,
                tenant_id=None,
            )
        assert "must be an approved or previously active (DEPRECATED) version" in str(
            exc_draft.value
        )

        # 4. Target DEPRECATED (previously known-good version) -> Valid!
        deprecated_target = ModelArtifactRecord(
            model_id="gpt-4o",
            version="1.0.0",
            provider_name="openrouter",
            requested_model="gpt-4o",
            actual_serving_model="openai/gpt-4o",
            display_name="GPT-4o Deprecated",
            capabilities=ModelCapabilities(),
            status=RegistryLifecycleStatus.DEPRECATED,
        )
        # Should not raise
        PromotionValidator.validate_rollback_preconditions(
            target_artifact=deprecated_target,
            current_active_artifact=active_target,
            scope=ScopeType.GLOBAL,
            tenant_id=None,
        )
