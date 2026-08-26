"""
AegisAI — LLMOps Registry Unit Tests

Validates contracts, canonical checksum calculation, lifecycle state transitions,
immutability constraints, and parameter validation across all four registries.
"""

from __future__ import annotations

import pytest

from aegisai.llmops.errors import (
    InvalidArtifactConfigurationError,
    InvalidLifecycleTransitionError,
    ScopeViolationError,
)
from aegisai.llmops.registry.contracts import (
    GuardrailPolicyArtifactRecord,
    ModelArtifactRecord,
    ModelCapabilities,
    ModelFallbackRole,
    PromptArtifactRecord,
    RegistryLifecycleStatus,
    RetrievalConfigArtifactRecord,
    ScopeType,
    compute_canonical_checksum,
    validate_lifecycle_transition,
)


class TestRegistryContractsAndValidation:
    """Unit test suite for LLMOps registry domain contracts and state machine."""

    def test_canonical_checksum_key_reordering(self) -> None:
        dict1 = {"model": "llama-3", "temperature": 0.7, "max_tokens": 1000}
        dict2 = {"max_tokens": 1000, "model": "llama-3", "temperature": 0.7}

        checksum1 = compute_canonical_checksum(dict1)
        checksum2 = compute_canonical_checksum(dict2)

        # Same semantic content with different key order must produce identical checksum
        assert checksum1 == checksum2
        assert len(checksum1) == 64

        # Modified value must produce different checksum
        dict3 = {"model": "llama-3", "temperature": 0.8, "max_tokens": 1000}
        assert compute_canonical_checksum(dict3) != checksum1

    def test_lifecycle_legal_transitions(self) -> None:
        # Legal sequence: DRAFT -> EVALUATING -> APPROVED -> ACTIVE -> DEPRECATED -> RETIRED
        validate_lifecycle_transition(
            RegistryLifecycleStatus.DRAFT, RegistryLifecycleStatus.EVALUATING
        )
        validate_lifecycle_transition(
            RegistryLifecycleStatus.EVALUATING, RegistryLifecycleStatus.APPROVED
        )
        validate_lifecycle_transition(
            RegistryLifecycleStatus.APPROVED, RegistryLifecycleStatus.ACTIVE
        )
        validate_lifecycle_transition(
            RegistryLifecycleStatus.ACTIVE, RegistryLifecycleStatus.DEPRECATED
        )
        validate_lifecycle_transition(
            RegistryLifecycleStatus.DEPRECATED, RegistryLifecycleStatus.RETIRED
        )

        # Rollback / re-activation: DEPRECATED -> ACTIVE
        validate_lifecycle_transition(
            RegistryLifecycleStatus.DEPRECATED, RegistryLifecycleStatus.ACTIVE
        )

    def test_lifecycle_illegal_transitions_raise(self) -> None:
        # DRAFT directly to ACTIVE is illegal (must be APPROVED first)
        with pytest.raises(
            InvalidLifecycleTransitionError, match="Illegal registry lifecycle transition"
        ):
            validate_lifecycle_transition(
                RegistryLifecycleStatus.DRAFT, RegistryLifecycleStatus.ACTIVE
            )

        # Terminal state: RETIRED cannot transition to anything
        with pytest.raises(
            InvalidLifecycleTransitionError, match="Illegal registry lifecycle transition"
        ):
            validate_lifecycle_transition(
                RegistryLifecycleStatus.RETIRED, RegistryLifecycleStatus.ACTIVE
            )

        with pytest.raises(
            InvalidLifecycleTransitionError, match="Illegal registry lifecycle transition"
        ):
            validate_lifecycle_transition(
                RegistryLifecycleStatus.RETIRED, RegistryLifecycleStatus.DRAFT
            )

    def test_model_artifact_defaults_and_identity(self) -> None:
        model = ModelArtifactRecord(
            model_id="nemotron-3.5",
            version="v1.0.0",
            provider_name="openrouter",
            requested_model="nvidia/nemotron-3.5-lightning:free",
            actual_serving_model="nvidia/nemotron-3.5-lightning",
            display_name="Nvidia Nemotron 3.5 Lightning",
            context_window=128000,
            capabilities=ModelCapabilities(supports_tools=True, supports_reasoning=True),
            fallback_role=ModelFallbackRole.PRIMARY,
        )

        assert model.requested_model != model.actual_serving_model
        assert model.capabilities.supports_tools is True
        assert model.capabilities.supports_reasoning is True
        assert model.status == RegistryLifecycleStatus.DRAFT
        assert len(model.checksum) == 64

    def test_prompt_scope_validation(self) -> None:
        # Global scope with tenant_id must raise ScopeViolationError
        with pytest.raises(ScopeViolationError, match="must not specify tenant_id"):
            PromptArtifactRecord(
                prompt_id="answer_system",
                version="v1.0",
                scope=ScopeType.GLOBAL,
                tenant_id="tenant-alpha",
                system_template="You are a helpful assistant.",
            )

        # Tenant scope without tenant_id must raise ScopeViolationError
        with pytest.raises(ScopeViolationError, match="requires a valid tenant_id"):
            PromptArtifactRecord(
                prompt_id="custom_tenant_prompt",
                version="v1.0",
                scope=ScopeType.TENANT,
                tenant_id=None,
                system_template="Custom tenant instructions.",
            )

        # Valid global prompt
        valid_global = PromptArtifactRecord(
            prompt_id="answer_system",
            version="v1.0",
            scope=ScopeType.GLOBAL,
            system_template="You are a helpful assistant.",
        )
        assert valid_global.scope == ScopeType.GLOBAL
        assert len(valid_global.checksum) == 64

    def test_retrieval_config_parameter_validation(self) -> None:
        # Invalid embedding dimension <= 0
        with pytest.raises(InvalidArtifactConfigurationError, match="Invalid embedding dimension"):
            RetrievalConfigArtifactRecord(
                config_id="hybrid_default",
                version="v1.0",
                embedding_model="BAAI/bge-m3",
                embedding_dimension=0,
            )

        # Invalid chunk overlap >= chunk size
        with pytest.raises(InvalidArtifactConfigurationError, match="Invalid chunk overlap"):
            RetrievalConfigArtifactRecord(
                config_id="hybrid_default",
                version="v1.0",
                embedding_model="BAAI/bge-m3",
                embedding_dimension=1024,
                chunk_size=512,
                chunk_overlap=512,
            )

        # Valid retrieval config
        valid_config = RetrievalConfigArtifactRecord(
            config_id="hybrid_default",
            version="v1.0",
            embedding_model="BAAI/bge-m3",
            embedding_dimension=1024,
            chunk_size=512,
            chunk_overlap=64,
            top_k=5,
            rrf_k=60,
        )
        assert valid_config.embedding_dimension == 1024
        assert len(valid_config.checksum) == 64

    def test_guardrail_policy_checksum_and_rollout(self) -> None:
        policy = GuardrailPolicyArtifactRecord(
            policy_id="default_strict",
            version="v1.0",
            rollout_mode="ENFORCE",
            policy_document={"injection_threshold": 0.85, "dlp_masking": True},
            rule_count=12,
        )
        assert policy.rollout_mode == "ENFORCE"
        assert policy.rule_count == 12
        assert len(policy.checksum) == 64
