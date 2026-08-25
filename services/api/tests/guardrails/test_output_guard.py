"""
AegisAI Guardrails — OutputGuard Unit & Integration Tests

Tests:
1. OutputGuard DLP detection (Secret, Credential, PII in model output).
2. OutputGuard sanitization (redacting secrets to [REDACTED_SECRET], [REDACTED_PII]).
3. Integration with existing CitationVerifier (valid citations, hallucinated citations, refusal).
4. Rollout modes (OFF, SHADOW, ENFORCE) with OutputGuard.
"""

from __future__ import annotations

import pytest

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.engine import GuardrailPolicyEngine
from aegisai.guardrails.enums import (
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    RolloutMode,
    SubjectType,
)
from aegisai.guardrails.guards.output import OutputGuard
from aegisai.guardrails.policy import GuardrailPolicy, RuleConfig
from aegisai.guardrails.registry import GuardrailRegistry
from aegisai.rag.types import ScoredChunk


@pytest.fixture()
def base_context() -> GuardrailContext:
    return GuardrailContext(
        request_id="req-output-01",
        tenant_id="tenant-alpha",
        user_id="usr-output",
        user_role="member",
        policy_id="output_policy_v1",
        policy_version="1.0.0",
        policy_checksum="4" * 64,
    )


class TestOutputGuard:
    @pytest.mark.asyncio
    async def test_output_guard_blocks_secret_leakage_in_enforce_mode(
        self, base_context: GuardrailContext
    ) -> None:
        registry = GuardrailRegistry()
        output_guard = OutputGuard()
        registry.register(output_guard)

        policy = GuardrailPolicy(
            policy_id="output_policy_v1",
            version="1.0.0",
            description="Block output leakages",
            rollout_mode=RolloutMode.ENFORCE,
            rules=[
                RuleConfig(
                    rule_id="block_output_secrets",
                    guard_type=GuardrailType.OUTPUT,
                    enabled=True,
                    severity=GuardrailSeverity.CRITICAL,
                    action="block",
                )
            ],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.ENFORCE
        )

        leaked_response = "Here is the key: sk-or-v1-" + "12345678" * 8

        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.OUTPUT],
            payload=leaked_response,
            context=base_context,
            subject_type=SubjectType.RESPONSE,
        )

        assert result.final_decision == GuardrailDecision.BLOCK
        assert result.is_blocked is True
        assert result.block_reason == "OUTPUT_DLP_VIOLATION"

    @pytest.mark.asyncio
    async def test_output_guard_sanitizes_pii_when_policy_specifies_sanitize(
        self, base_context: GuardrailContext
    ) -> None:
        registry = GuardrailRegistry()
        output_guard = OutputGuard()
        registry.register(output_guard)

        policy = GuardrailPolicy(
            policy_id="output_policy_v1",
            version="1.0.0",
            description="Sanitize PII in output",
            rollout_mode=RolloutMode.ENFORCE,
            rules=[
                RuleConfig(
                    rule_id="sanitize_pii",
                    guard_type=GuardrailType.OUTPUT,
                    enabled=True,
                    severity=GuardrailSeverity.MEDIUM,
                    action="sanitize",
                )
            ],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.ENFORCE
        )

        pii_response = "Contact the user at user.support@example.com for further help."

        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.OUTPUT],
            payload=pii_response,
            context=base_context,
            subject_type=SubjectType.RESPONSE,
        )

        assert result.final_decision == GuardrailDecision.SANITIZE
        assert result.is_blocked is False
        assert "[REDACTED_PII]" in result.effective_payload
        assert "user.support@example.com" not in result.effective_payload

    @pytest.mark.asyncio
    async def test_output_guard_verifies_grounding_with_citation_verifier(
        self, base_context: GuardrailContext
    ) -> None:
        guard = OutputGuard()
        chunks = [
            ScoredChunk(
                chunk_id="chunk-01",
                document_id="doc-01",
                tenant_id="tenant-alpha",
                document_title="Aegis Architecture",
                chunk_index=0,
                content="AegisAI employs automated lease recovery and heartbeat reconciliation.",
                score=0.95,
            )
        ]

        # Valid cited answer
        valid_answer = "AegisAI uses automated lease recovery for resiliency. [1]"
        record_valid = await guard.evaluate(
            payload={"answer": valid_answer, "retrieved_chunks": chunks},
            context=base_context,
            subject_type=SubjectType.RESPONSE,
        )
        assert record_valid.decision == GuardrailDecision.ALLOW
        assert record_valid.reason_code == "OUTPUT_PASSED_ALL_CHECKS"

        # Hallucinated citation index out of bounds ([99])
        hallucinated_answer = "AegisAI runs on custom silicon hardware. [99]"
        record_invalid = await guard.evaluate(
            payload={"answer": hallucinated_answer, "retrieved_chunks": chunks},
            context=base_context,
            subject_type=SubjectType.RESPONSE,
        )
        assert record_invalid.decision in (GuardrailDecision.FLAG, GuardrailDecision.BLOCK)
        assert record_invalid.reason_code == "OUTPUT_CITATION_INVALID"

    @pytest.mark.asyncio
    async def test_output_guard_in_shadow_mode_never_blocks_or_sanitizes(
        self, base_context: GuardrailContext
    ) -> None:
        registry = GuardrailRegistry()
        output_guard = OutputGuard()
        registry.register(output_guard)

        policy = GuardrailPolicy(
            policy_id="output_policy_v1",
            version="1.0.0",
            description="Shadow policy",
            rollout_mode=RolloutMode.SHADOW,
            rules=[
                RuleConfig(
                    rule_id="block_secrets",
                    guard_type=GuardrailType.OUTPUT,
                    enabled=True,
                    severity=GuardrailSeverity.CRITICAL,
                    action="block",
                )
            ],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.SHADOW
        )

        secret_text = "API key is sk-or-v1-" + "99998888" * 8

        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.OUTPUT],
            payload=secret_text,
            context=base_context,
            subject_type=SubjectType.RESPONSE,
        )

        assert result.final_decision == GuardrailDecision.ALLOW
        assert result.is_blocked is False
        assert result.effective_payload == secret_text
