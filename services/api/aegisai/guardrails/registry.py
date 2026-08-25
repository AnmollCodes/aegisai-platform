"""
AegisAI — Guardrails Registry

Provides an application-owned, deterministic registry for managing guardrail instances
without global mutable singletons.
"""

from __future__ import annotations

from aegisai.guardrails.contracts import Guardrail
from aegisai.guardrails.enums import GuardrailType
from aegisai.guardrails.errors import GuardrailConfigurationError


class GuardrailRegistry:
    """Registry maintaining registered guardrail evaluators with duplicate protection."""

    def __init__(self) -> None:
        self._guards: dict[str, Guardrail] = {}

    def register(self, guard: Guardrail) -> None:
        """Register a new guardrail instance.

        Raises:
            GuardrailConfigurationError if a guard with the same name is already registered.
        """
        if guard.name in self._guards:
            raise GuardrailConfigurationError(
                f"Guardrail with name '{guard.name}' is already registered."
            )
        self._guards[guard.name] = guard

    def get_guard(self, name: str) -> Guardrail | None:
        """Look up a guardrail by name."""
        return self._guards.get(name)

    def has_guard(self, name: str) -> bool:
        """Check if a guardrail name is registered."""
        return name in self._guards

    def get_guards_for_types(self, guard_types: list[GuardrailType]) -> list[Guardrail]:
        """Return all registered guards matching the requested types in deterministic order."""
        type_set = set(guard_types)
        return [g for g in self._guards.values() if g.guard_type in type_set]

    def list_guards(self) -> list[Guardrail]:
        """Return all registered guards in insertion order."""
        return list(self._guards.values())

    def clear(self) -> None:
        """Clear all registered guards (used primarily in test cleanup)."""
        self._guards.clear()
