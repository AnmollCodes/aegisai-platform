"""
AegisAI — Guardrails Protocols & Core Contracts

Defines the runtime interfaces for Guardrail components, Policy Engines, and Registries.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.decisions import BoundaryDecisionResult, GuardrailDecisionRecord
from aegisai.guardrails.enums import GuardrailType, SubjectType


@runtime_checkable
class Guardrail(Protocol):
    """Protocol for an individual guardrail evaluation component."""

    @property
    def guard_type(self) -> GuardrailType:
        """Return the functional guard type."""
        ...

    @property
    def name(self) -> str:
        """Return the unique guard identifier."""
        ...

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        """Evaluate a payload against this guardrail's active policy.

        Args:
            payload: The target object to inspect (text, chunk, dict, tool args).
            context: Trusted execution context metadata.
            subject_type: The semantic entity type being evaluated.

        Returns:
            GuardrailDecisionRecord with decision, severity, and metadata.
        """
        ...


@runtime_checkable
class PolicyEngine(Protocol):
    """Protocol for policy evaluation and decision aggregation."""

    async def evaluate_boundary(
        self,
        guard_types: list[GuardrailType],
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> BoundaryDecisionResult:
        """Evaluate all registered guards for a specific policy boundary."""
        ...
