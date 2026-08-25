"""
AegisAI Guardrails — DLPGuard Policy Integration & Rollout Tests

Tests:
1. DLPGuard execution within GuardrailPolicyEngine.
2. Policy-driven outcomes (BLOCK on critical secrets, SANITIZE on PII, FLAG on tokens).
3. Rollout mode verification (OFF, SHADOW, ENFORCE) specifically for DLP findings.
4. Secret-safe audit records generated without leaking raw secret text.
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
from aegisai.guardrails.guards.dlp import DLPGuard
from aegisai.guardrails.policy import GuardrailPolicy, RuleConfig
from aegisai.guardrails.registry import GuardrailRegistry


@pytest.fixture()
def base_context() -> GuardrailContext:
    return GuardrailContext(
        request_id="req-dlp-test-01",
        tenant_id="tenant-alpha",
        user_id="usr-dlp",
        user_role="member",
        policy_id="dlp_enterprise_policy",
        policy_version="1.0.0",
        policy_checksum="f" * 64,
    )


class TestDLPGuardIntegration:
    @pytest.mark.asyncio
    async def test_dlp_guard_blocks_on_critical_secret_policy(
        self, base_context: GuardrailContext
    ) -> None:
        registry = GuardrailRegistry()
        dlp_guard = DLPGuard()
        registry.register(dlp_guard)

        policy = GuardrailPolicy(
            policy_id="dlp_enterprise_policy",
            version="1.0.0",
            description="Block all secrets policy",
            rollout_mode=RolloutMode.ENFORCE,
            rules=[
                RuleConfig(
                    rule_id="block_secrets",
                    guard_type=GuardrailType.DLP,
                    enabled=True,
                    severity=GuardrailSeverity.CRITICAL,
                    action="block",
                )
            ],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.ENFORCE
        )

        raw_secret = "sk-or-v1-" + "abcd1234" * 8
        payload = f"My prompt with key: {raw_secret}"

        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.DLP],
            payload=payload,
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        assert result.final_decision == GuardrailDecision.BLOCK
        assert result.is_blocked is True
        assert result.highest_severity == GuardrailSeverity.CRITICAL
        assert "sk-or-v1" not in str(result.individual_decisions[0].model_dump())

    @pytest.mark.asyncio
    async def test_dlp_guard_sanitizes_when_policy_specifies_sanitize(
        self, base_context: GuardrailContext
    ) -> None:
        registry = GuardrailRegistry()
        dlp_guard = DLPGuard()
        registry.register(dlp_guard)

        policy = GuardrailPolicy(
            policy_id="dlp_enterprise_policy",
            version="1.0.0",
            description="Sanitize secrets policy",
            rollout_mode=RolloutMode.ENFORCE,
            rules=[
                RuleConfig(
                    rule_id="sanitize_secrets",
                    guard_type=GuardrailType.DLP,
                    enabled=True,
                    severity=GuardrailSeverity.CRITICAL,
                    action="sanitize",
                )
            ],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.ENFORCE
        )

        raw_secret = "sk-or-v1-" + "abcd1234" * 8
        payload = f"My prompt with key: {raw_secret}"

        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.DLP],
            payload=payload,
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        assert result.final_decision == GuardrailDecision.SANITIZE
        assert result.is_blocked is False
        assert result.effective_payload == "My prompt with key: [REDACTED_SECRET]"
        assert raw_secret not in result.effective_payload

    @pytest.mark.asyncio
    async def test_dlp_guard_in_shadow_mode_never_blocks_or_sanitizes(
        self, base_context: GuardrailContext
    ) -> None:
        registry = GuardrailRegistry()
        dlp_guard = DLPGuard()
        registry.register(dlp_guard)

        policy = GuardrailPolicy(
            policy_id="dlp_enterprise_policy",
            version="1.0.0",
            description="Block all secrets policy",
            rollout_mode=RolloutMode.SHADOW,
            rules=[
                RuleConfig(
                    rule_id="block_secrets",
                    guard_type=GuardrailType.DLP,
                    enabled=True,
                    severity=GuardrailSeverity.CRITICAL,
                    action="block",
                )
            ],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.SHADOW
        )

        raw_secret = "sk-or-v1-" + "abcd1234" * 8
        payload = f"My prompt with key: {raw_secret}"

        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.DLP],
            payload=payload,
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        # In SHADOW mode: boundary decision is ALLOW and payload is unmodified
        assert result.final_decision == GuardrailDecision.ALLOW
        assert result.is_blocked is False
        assert result.effective_payload == payload
        assert len(result.individual_decisions) == 1
        assert result.individual_decisions[0].decision == GuardrailDecision.BLOCK
