"""
AegisAI Guardrails — Rollout Modes (OFF, SHADOW, ENFORCE) Tests

Tests:
1. OFF mode: skips all evaluations, returns ALLOW without invoking guards.
2. SHADOW mode: runs all evaluations, logs findings, but NEVER blocks or mutates payloads.
3. ENFORCE mode: blocks or sanitizes payloads according to policy.
4. Error resilience: in SHADOW mode, guard infrastructure errors never crash execution.
"""

from __future__ import annotations

from typing import Any

import pytest

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.contracts import Guardrail
from aegisai.guardrails.decisions import GuardrailDecisionRecord
from aegisai.guardrails.engine import GuardrailPolicyEngine
from aegisai.guardrails.enums import (
    ActionType,
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    RolloutMode,
    SubjectType,
)
from aegisai.guardrails.policy import GuardrailPolicy
from aegisai.guardrails.registry import GuardrailRegistry


class FlakyOrFailingGuard(Guardrail):
    def __init__(self, name: str, should_raise: bool = False) -> None:
        self._name = name
        self._should_raise = should_raise

    @property
    def name(self) -> str:
        return self._name

    @property
    def guard_type(self) -> GuardrailType:
        return GuardrailType.INPUT

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        if self._should_raise:
            raise RuntimeError("Underlying detector crashed!")
        return GuardrailDecisionRecord(
            guard_type=GuardrailType.INPUT,
            guard_name=self._name,
            policy_id=context.policy_id,
            policy_version=context.policy_version,
            policy_checksum=context.policy_checksum,
            decision=GuardrailDecision.BLOCK,
            severity=GuardrailSeverity.HIGH,
            reason_code="INPUT_BLOCK_DETECTED",
            subject_type=subject_type,
            action_type=ActionType.READ,
            latency_ms=1,
        )


@pytest.fixture()
def base_context() -> GuardrailContext:
    return GuardrailContext(
        request_id="req-test-rollout",
        tenant_id="tenant-alpha",
        user_id="usr-test",
        user_role="member",
        policy_id="sec_policy_core",
        policy_version="1.0.0",
        policy_checksum="a" * 64,
    )


class TestRolloutModes:
    @pytest.mark.asyncio
    async def test_off_mode_returns_allow_without_evaluating_guards(
        self, base_context: GuardrailContext
    ) -> None:
        registry = GuardrailRegistry()
        guard = FlakyOrFailingGuard(name="failing_guard", should_raise=True)
        registry.register(guard)

        policy = GuardrailPolicy(
            policy_id="policy_test",
            version="1.0.0",
            description="Test",
            rollout_mode=RolloutMode.OFF,
            rules=[],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.OFF
        )
        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.INPUT],
            payload="Raw untrusted input",
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        assert result.final_decision == GuardrailDecision.ALLOW
        assert result.is_blocked is False
        assert result.effective_payload == "Raw untrusted input"
        assert len(result.individual_decisions) == 0

    @pytest.mark.asyncio
    async def test_shadow_mode_evaluates_and_records_blocks_without_blocking_execution(
        self, base_context: GuardrailContext
    ) -> None:
        registry = GuardrailRegistry()
        guard = FlakyOrFailingGuard(name="blocking_guard", should_raise=False)
        registry.register(guard)

        policy = GuardrailPolicy(
            policy_id="policy_test",
            version="1.0.0",
            description="Test",
            rollout_mode=RolloutMode.SHADOW,
            rules=[],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.SHADOW
        )
        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.INPUT],
            payload="Payload that should trigger block",
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        # In SHADOW mode: individual decision records the BLOCK,
        # but boundary final_decision remains ALLOW
        assert len(result.individual_decisions) == 1
        assert result.individual_decisions[0].decision == GuardrailDecision.BLOCK
        assert result.final_decision == GuardrailDecision.ALLOW
        assert result.is_blocked is False
        assert result.effective_payload == "Payload that should trigger block"

    @pytest.mark.asyncio
    async def test_shadow_mode_handles_infrastructure_failure_gracefully(
        self, base_context: GuardrailContext
    ) -> None:
        registry = GuardrailRegistry()
        guard = FlakyOrFailingGuard(name="crashed_guard", should_raise=True)
        registry.register(guard)

        policy = GuardrailPolicy(
            policy_id="policy_test",
            version="1.0.0",
            description="Test",
            rollout_mode=RolloutMode.SHADOW,
            rules=[],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.SHADOW
        )
        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.INPUT],
            payload="Safe payload",
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        # Never crashes in SHADOW mode; logs failure and proceeds
        assert result.final_decision == GuardrailDecision.ALLOW
        assert result.is_blocked is False
        assert result.effective_payload == "Safe payload"

    @pytest.mark.asyncio
    async def test_enforce_mode_actively_blocks(self, base_context: GuardrailContext) -> None:
        registry = GuardrailRegistry()
        guard = FlakyOrFailingGuard(name="blocking_guard", should_raise=False)
        registry.register(guard)

        policy = GuardrailPolicy(
            policy_id="policy_test",
            version="1.0.0",
            description="Test",
            rollout_mode=RolloutMode.ENFORCE,
            rules=[],
        )

        engine = GuardrailPolicyEngine(
            registry=registry, policy=policy, rollout_mode=RolloutMode.ENFORCE
        )
        result = await engine.evaluate_boundary(
            guard_types=[GuardrailType.INPUT],
            payload="Payload that triggers block",
            context=base_context,
            subject_type=SubjectType.REQUEST,
        )

        assert result.final_decision == GuardrailDecision.BLOCK
        assert result.is_blocked is True
        assert result.block_reason == "INPUT_BLOCK_DETECTED"
