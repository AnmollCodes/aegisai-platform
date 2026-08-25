"""
AegisAI — Input Guardrail Component

Implements the Guardrail protocol for user input inspection, coordinating
canonicalization and PromptInjectionDetector with policy engine decisions.
"""

from __future__ import annotations

import time
from typing import Any, ClassVar

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.contracts import Guardrail
from aegisai.guardrails.decisions import GuardrailDecisionRecord
from aegisai.guardrails.detectors.injection import (
    InjectionFinding,
    PromptInjectionDetector,
)
from aegisai.guardrails.enums import (
    ActionType,
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    SubjectType,
)


class InputGuard(Guardrail):
    """Guardrail component scanning incoming prompts and messages for injection attacks."""

    NAME: ClassVar[str] = "input_guard"
    MAX_SCAN_BYTES: ClassVar[int] = 32_768  # 32 KB scan cutoff

    def __init__(
        self,
        detector: PromptInjectionDetector | None = None,
        max_scan_bytes: int = MAX_SCAN_BYTES,
    ) -> None:
        self._detector = detector or PromptInjectionDetector()
        self._max_scan_bytes = max_scan_bytes

    @property
    def guard_type(self) -> GuardrailType:
        return GuardrailType.INPUT

    @property
    def name(self) -> str:
        return self.NAME

    def _detect_injections(self, text: str, subject_type: SubjectType) -> list[InjectionFinding]:
        """Run prompt injection detector over bounded scan window."""
        scan_text = text[: self._max_scan_bytes]
        return self._detector.detect(scan_text, subject_type=subject_type)

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        """Evaluate input payload for prompt injection signatures and return decision record."""
        start_ns = time.perf_counter_ns()

        if not isinstance(payload, str):
            payload_str = str(payload) if payload is not None else ""
        else:
            payload_str = payload

        findings = self._detect_injections(payload_str, subject_type=subject_type)
        latency_ms = max(0, int((time.perf_counter_ns() - start_ns) / 1_000_000))

        if not findings:
            return GuardrailDecisionRecord(
                guard_type=self.guard_type,
                guard_name=self.name,
                policy_id=context.policy_id,
                policy_version=context.policy_version,
                policy_checksum=context.policy_checksum,
                decision=GuardrailDecision.ALLOW,
                severity=GuardrailSeverity.INFO,
                reason_code="INPUT_PASSED_ALL_CHECKS",
                subject_type=subject_type,
                action_type=ActionType.READ,
                latency_ms=latency_ms,
                violation_metadata={"findings_count": 0},
            )

        highest_severity = max(
            (f.severity for f in findings),
            key=lambda s: {
                GuardrailSeverity.CRITICAL: 5,
                GuardrailSeverity.HIGH: 4,
                GuardrailSeverity.MEDIUM: 3,
                GuardrailSeverity.LOW: 2,
                GuardrailSeverity.INFO: 1,
            }.get(s, 0),
        )

        rule_action = (
            context.metadata.get("rule_action") or context.metadata.get("input_action") or ""
        ).lower()

        if rule_action == "flag":
            return GuardrailDecisionRecord(
                guard_type=self.guard_type,
                guard_name=self.name,
                policy_id=context.policy_id,
                policy_version=context.policy_version,
                policy_checksum=context.policy_checksum,
                decision=GuardrailDecision.FLAG,
                severity=highest_severity,
                reason_code="INPUT_PROMPT_INJECTION_FLAGGED",
                subject_type=subject_type,
                action_type=ActionType.READ,
                latency_ms=latency_ms,
                violation_metadata={
                    "findings_count": len(findings),
                    "rules": list({f.rule_id for f in findings}),
                },
            )

        # Default for prompt injection in ENFORCE mode is BLOCK
        return GuardrailDecisionRecord(
            guard_type=self.guard_type,
            guard_name=self.name,
            policy_id=context.policy_id,
            policy_version=context.policy_version,
            policy_checksum=context.policy_checksum,
            decision=GuardrailDecision.BLOCK,
            severity=highest_severity,
            reason_code="INPUT_PROMPT_INJECTION_DETECTED",
            subject_type=subject_type,
            action_type=ActionType.READ,
            latency_ms=latency_ms,
            violation_metadata={
                "findings_count": len(findings),
                "rules": list({f.rule_id for f in findings}),
            },
        )
