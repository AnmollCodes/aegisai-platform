"""
AegisAI Guardrails — Registry Unit Tests

Tests:
1. Guard registration and retrieval.
2. Duplicate guard name rejection.
3. Filtering by GuardrailType with deterministic ordering.
4. Independent registry instances (no global mutable state).
5. Missing guard handling.
"""

from __future__ import annotations

from typing import Any

import pytest

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.contracts import Guardrail
from aegisai.guardrails.decisions import GuardrailDecisionRecord
from aegisai.guardrails.enums import (
    ActionType,
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    SubjectType,
)
from aegisai.guardrails.errors import GuardrailConfigurationError
from aegisai.guardrails.registry import GuardrailRegistry


class DummyGuard(Guardrail):
    def __init__(self, name: str, guard_type: GuardrailType) -> None:
        self._name = name
        self._guard_type = guard_type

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
            decision=GuardrailDecision.ALLOW,
            severity=GuardrailSeverity.INFO,
            reason_code="DUMMY_ALLOW",
            subject_type=subject_type,
            action_type=ActionType.READ,
            latency_ms=1,
        )


class TestGuardrailRegistry:
    def test_register_and_get_guard(self) -> None:
        registry = GuardrailRegistry()
        guard = DummyGuard(name="test_input_guard", guard_type=GuardrailType.INPUT)
        registry.register(guard)

        retrieved = registry.get_guard("test_input_guard")
        assert retrieved is guard
        assert retrieved.name == "test_input_guard"
        assert retrieved.guard_type == GuardrailType.INPUT

    def test_duplicate_registration_rejected(self) -> None:
        registry = GuardrailRegistry()
        guard1 = DummyGuard(name="duplicate_name", guard_type=GuardrailType.INPUT)
        guard2 = DummyGuard(name="duplicate_name", guard_type=GuardrailType.DLP)
        registry.register(guard1)

        with pytest.raises(GuardrailConfigurationError, match="already registered"):
            registry.register(guard2)

    def test_get_guards_for_types_deterministic_order(self) -> None:
        registry = GuardrailRegistry()
        g1 = DummyGuard(name="input_1", guard_type=GuardrailType.INPUT)
        g2 = DummyGuard(name="dlp_1", guard_type=GuardrailType.DLP)
        g3 = DummyGuard(name="output_1", guard_type=GuardrailType.OUTPUT)
        g4 = DummyGuard(name="input_2", guard_type=GuardrailType.INPUT)

        registry.register(g1)
        registry.register(g2)
        registry.register(g3)
        registry.register(g4)

        input_and_dlp = registry.get_guards_for_types([GuardrailType.INPUT, GuardrailType.DLP])
        assert [g.name for g in input_and_dlp] == ["input_1", "dlp_1", "input_2"]

    def test_multiple_registries_are_isolated(self) -> None:
        r1 = GuardrailRegistry()
        r2 = GuardrailRegistry()

        g = DummyGuard(name="g1", guard_type=GuardrailType.INPUT)
        r1.register(g)

        assert r1.has_guard("g1") is True
        assert r2.has_guard("g1") is False

    def test_missing_guard_returns_none(self) -> None:
        registry = GuardrailRegistry()
        assert registry.get_guard("non_existent") is None
        assert registry.has_guard("non_existent") is False
