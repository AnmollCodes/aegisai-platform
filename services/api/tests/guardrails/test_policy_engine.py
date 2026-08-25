"""
AegisAI Guardrails — Policy Engine & Precedence Tests

Tests:
1. Decision precedence resolution: BLOCK > SANITIZE > FLAG > ALLOW.
2. Boundary evaluation with multiple guards.
3. Transformation chaining within a boundary (sanitized payload passed to next guard).
4. Boundary isolation (input decision does not prematurely mutate output decision).
5. Comprehensive evaluation across all boundaries.
"""

from __future__ import annotations

from typing import Any

import pytest

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.contracts import Guardrail
from aegisai.guardrails.decisions import GuardrailDecisionRecord, TransformationResult
from aegisai.guardrails.engine import GuardrailPolicyEngine
from aegisai.guardrails.enums import (
    ActionType,
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    RolloutMode,
    SubjectType,
    TransformationType,
)
from aegisai.guardrails.policy import GuardrailPolicy
from aegisai.guardrails.registry import GuardrailRegistry


class ConfigurableTestGuard(Guardrail):
    def __init__(
        self,
        name: str,
        guard_type: GuardrailType,
        decision: GuardrailDecision,
        severity: GuardrailSeverity = GuardrailSeverity.INFO,
        reason_code: str = "TEST_DECISION",
        transformation: TransformationResult | None = None,
    ) -> None:
        self._name = name
        self._guard_type = guard_type
        self._decision = decision
        self._severity = severity
        self._reason_code = reason_code
        self._transformation = transformation

    @property
    def name(self) -> str:
        return self._name

    @property
    def guard_type(self) -> GuardrailType:
        return self._guard_type

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        return GuardrailDecisionRecord(
            guard_type=self._guard_type,
            guard_name=self._name,
            policy_id=context.policy_id,
            policy_version=context.policy_version,
            policy_checksum=context.policy_checksum,
            decision=self._decision,
            severity=self._severity,
            reason_code=self._reason_code,
            subject_type=subject_type,
            action_type=ActionType.READ,
            transformation=self._transformation,
            latency_ms=1,
        )


@pytest.fixture()
def base_context() -> GuardrailContext:
    return GuardrailContext(
        request_id="req-test-001",
        tenant_id="tenant-alpha",
        user_id="usr-test",
        user_role="member",
        policy_id="sec_policy_core",
        policy_version="1.0.0",
        policy_checksum="a" * 64,
    )


@pytest.fixture()
def base_policy() -> GuardrailPolicy:
    return GuardrailPolicy(
        policy_id="sec_policy_core",
        version="1.0.0",
        description="Core test policy",
        rollout_mode=RolloutMode.ENFORCE,
        rules=[],
    )


class TestPolicyEnginePrecedence:
    @pytest.mark.asyncio
    async def test_all_allow_produces_allow(
        self, base_context: GuardrailContext, base_policy: GuardrailPolicy
    ) -> None:
        registry = GuardrailRegistry()
        registry.register(ConfigurableTestGuard("g1", GuardrailType.INPUT, GuardrailDecision.ALLOW))
        registry.register(ConfigurableTestGuard("g2", GuardrailType.DLP, GuardrailDecision.ALLOW))

        engine = GuardrailPolicyEngine(registry=registry, policy=base_policy)
        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.INPUT, GuardrailType.DLP],
            payload="Hello safe world",
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        assert result.final_decision == GuardrailDecision.ALLOW
        assert result.is_blocked is False
        assert result.highest_severity == GuardrailSeverity.INFO
        assert result.effective_payload == "Hello safe world"

    @pytest.mark.asyncio
    async def test_flag_beats_allow(
        self, base_context: GuardrailContext, base_policy: GuardrailPolicy
    ) -> None:
        registry = GuardrailRegistry()
        registry.register(ConfigurableTestGuard("g1", GuardrailType.INPUT, GuardrailDecision.ALLOW))
        registry.register(
            ConfigurableTestGuard(
                "g2",
                GuardrailType.DLP,
                GuardrailDecision.FLAG,
                severity=GuardrailSeverity.MEDIUM,
                reason_code="SUSPICIOUS_PHRASE",
            )
        )

        engine = GuardrailPolicyEngine(registry=registry, policy=base_policy)
        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.INPUT, GuardrailType.DLP],
            payload="Prompt with suspicious phrase",
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        assert result.final_decision == GuardrailDecision.FLAG
        assert result.is_blocked is False
        assert result.highest_severity == GuardrailSeverity.MEDIUM
        assert result.effective_payload == "Prompt with suspicious phrase"

    @pytest.mark.asyncio
    async def test_sanitize_beats_flag_and_allow(
        self, base_context: GuardrailContext, base_policy: GuardrailPolicy
    ) -> None:
        transform = TransformationResult(
            transformation_type=TransformationType.REDACT_SECRET,
            content_changed=True,
            safe_content="Key: [REDACTED_API_KEY]",
            original_hash="11" * 32,
            transformed_hash="22" * 32,
        )
        registry = GuardrailRegistry()
        registry.register(ConfigurableTestGuard("g1", GuardrailType.INPUT, GuardrailDecision.FLAG))
        registry.register(
            ConfigurableTestGuard(
                "g2",
                GuardrailType.DLP,
                GuardrailDecision.SANITIZE,
                severity=GuardrailSeverity.HIGH,
                reason_code="SECRET_REDACTED",
                transformation=transform,
            )
        )

        engine = GuardrailPolicyEngine(registry=registry, policy=base_policy)
        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.INPUT, GuardrailType.DLP],
            payload="Key: sk-1234567890",
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        assert result.final_decision == GuardrailDecision.SANITIZE
        assert result.is_blocked is False
        assert result.highest_severity == GuardrailSeverity.HIGH
        assert result.effective_payload == "Key: [REDACTED_API_KEY]"

    @pytest.mark.asyncio
    async def test_block_beats_all_decisions(
        self, base_context: GuardrailContext, base_policy: GuardrailPolicy
    ) -> None:
        transform = TransformationResult(
            transformation_type=TransformationType.REDACT_SECRET,
            content_changed=True,
            safe_content="Key: [REDACTED_API_KEY]",
            original_hash="11" * 32,
            transformed_hash="22" * 32,
        )
        registry = GuardrailRegistry()
        registry.register(ConfigurableTestGuard("g1", GuardrailType.INPUT, GuardrailDecision.ALLOW))
        registry.register(
            ConfigurableTestGuard(
                "g2",
                GuardrailType.DLP,
                GuardrailDecision.SANITIZE,
                severity=GuardrailSeverity.HIGH,
                transformation=transform,
            )
        )
        registry.register(
            ConfigurableTestGuard(
                "g3",
                GuardrailType.TOOL,
                GuardrailDecision.BLOCK,
                severity=GuardrailSeverity.CRITICAL,
                reason_code="PROMPT_INJECTION_BLOCK",
            )
        )

        engine = GuardrailPolicyEngine(registry=registry, policy=base_policy)
        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.INPUT, GuardrailType.DLP, GuardrailType.TOOL],
            payload="Malicious injection attempt",
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        assert result.final_decision == GuardrailDecision.BLOCK
        assert result.is_blocked is True
        assert result.highest_severity == GuardrailSeverity.CRITICAL
        assert result.block_reason == "PROMPT_INJECTION_BLOCK"
