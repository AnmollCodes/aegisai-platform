"""
AegisAI — Guardrails Policy Engine

Provides policy evaluation, multi-guard boundary execution, and deterministic
decision aggregation based on the strict precedence ladder:
BLOCK > SANITIZE > FLAG > ALLOW.
"""

from __future__ import annotations

import time
from typing import Any

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.decisions import (
    BoundaryDecisionResult,
    GuardrailDecisionRecord,
)
from aegisai.guardrails.enums import (
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    RolloutMode,
    SubjectType,
)
from aegisai.guardrails.errors import GuardrailInfrastructureError
from aegisai.guardrails.policy import GuardrailPolicy
from aegisai.guardrails.registry import GuardrailRegistry
from aegisai.logging import get_logger

logger = get_logger(__name__)

# Precedence rank mapping: Higher integer indicates higher precedence
_DECISION_PRECEDENCE: dict[GuardrailDecision, int] = {
    GuardrailDecision.BLOCK: 4,
    GuardrailDecision.SANITIZE: 3,
    GuardrailDecision.FLAG: 2,
    GuardrailDecision.ALLOW: 1,
}

_SEVERITY_PRECEDENCE: dict[GuardrailSeverity, int] = {
    GuardrailSeverity.CRITICAL: 5,
    GuardrailSeverity.HIGH: 4,
    GuardrailSeverity.MEDIUM: 3,
    GuardrailSeverity.LOW: 2,
    GuardrailSeverity.INFO: 1,
}


class GuardrailPolicyEngine:
    """Orchestrates guardrail evaluations across operational boundaries."""

    def __init__(
        self,
        registry: GuardrailRegistry,
        policy: GuardrailPolicy,
        rollout_mode: RolloutMode | None = None,
    ) -> None:
        self._registry = registry
        self._policy = policy
        self._rollout_mode = rollout_mode or policy.rollout_mode

    @property
    def policy(self) -> GuardrailPolicy:
        """Return the active policy document."""
        return self._policy

    @property
    def rollout_mode(self) -> RolloutMode:
        """Return the effective rollout mode."""
        return self._rollout_mode

    def _resolve_precedence(self, decisions: list[GuardrailDecisionRecord]) -> GuardrailDecision:
        """Resolve a list of decisions into a single aggregate decision."""
        if not decisions:
            return GuardrailDecision.ALLOW

        return max(
            (d.decision for d in decisions),
            key=lambda d: _DECISION_PRECEDENCE.get(d, 0),
        )

    def _resolve_highest_severity(
        self, decisions: list[GuardrailDecisionRecord]
    ) -> GuardrailSeverity:
        """Determine the highest severity level across decisions."""
        if not decisions:
            return GuardrailSeverity.INFO

        return max(
            (d.severity for d in decisions),
            key=lambda s: _SEVERITY_PRECEDENCE.get(s, 0),
        )

    async def evaluate_boundary(
        self,
        guard_types: list[GuardrailType],
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> BoundaryDecisionResult:
        """Evaluate all registered guards matching the requested boundary.

        Args:
            guard_types: The functional types of guards to execute.
            payload: Target data payload to inspect.
            context: Trusted execution context.
            subject_type: Semantic entity type.

        Returns:
            BoundaryDecisionResult with aggregated decision and effective payload.
        """
        # 1. Quick bypass in OFF mode
        if self._rollout_mode == RolloutMode.OFF:
            return BoundaryDecisionResult(
                boundary_name=subject_type.value,
                final_decision=GuardrailDecision.ALLOW,
                highest_severity=GuardrailSeverity.INFO,
                effective_payload=payload,
                individual_decisions=[],
                total_latency_ms=0,
                is_blocked=False,
            )

        start_ns = time.perf_counter_ns()
        decisions: list[GuardrailDecisionRecord] = []
        current_payload = payload
        block_reason: str | None = None

        # 2. Sequential guard evaluation
        guards = self._registry.get_guards_for_types(guard_types)
        for guard in guards:
            try:
                # Find configured policy rules for this guard type
                rules = self._policy.get_rules_for_guard(guard.guard_type)
                guard_context = context
                if rules:
                    dominant_rule = rules[0]
                    merged_metadata = dict(context.metadata)
                    if "rule_action" not in merged_metadata or not merged_metadata["rule_action"]:
                        merged_metadata["rule_action"] = dominant_rule.action
                    merged_metadata["rule_parameters"] = dominant_rule.parameters
                    guard_context = context.model_copy(update={"metadata": merged_metadata})

                record = await guard.evaluate(current_payload, guard_context, subject_type)
                decisions.append(record)

                if record.decision == GuardrailDecision.BLOCK and not block_reason:
                    block_reason = record.reason_code

                # Propagate sanitization downstream within the boundary
                if (
                    record.decision == GuardrailDecision.SANITIZE
                    and record.transformation
                    and record.transformation.content_changed
                ):
                    current_payload = record.transformation.safe_content

            except Exception as e:
                logger.error(
                    "guardrail_evaluation_error",
                    guard_name=guard.name,
                    guard_type=guard.guard_type.value,
                    error=str(e),
                    rollout_mode=self._rollout_mode.value,
                    request_id=context.request_id,
                )
                if self._rollout_mode == RolloutMode.ENFORCE:
                    raise GuardrailInfrastructureError(
                        f"Guardrail '{guard.name}' failed during evaluation: {e}"
                    ) from e
                # In SHADOW mode, record error in telemetry but do not crash

        total_latency_ms = max(0, int((time.perf_counter_ns() - start_ns) / 1_000_000))
        final_decision = self._resolve_precedence(decisions)
        highest_severity = self._resolve_highest_severity(decisions)

        # 3. Apply Rollout Mode Overrides
        if self._rollout_mode == RolloutMode.SHADOW:
            effective_decision = GuardrailDecision.ALLOW
            effective_payload = payload  # SHADOW never mutates original payload
            is_blocked = False
        else:
            effective_decision = final_decision
            effective_payload = current_payload
            is_blocked = final_decision == GuardrailDecision.BLOCK

        return BoundaryDecisionResult(
            boundary_name=subject_type.value,
            final_decision=effective_decision,
            highest_severity=highest_severity,
            effective_payload=effective_payload,
            individual_decisions=decisions,
            total_latency_ms=total_latency_ms,
            is_blocked=is_blocked,
            block_reason=block_reason if is_blocked else None,
        )
