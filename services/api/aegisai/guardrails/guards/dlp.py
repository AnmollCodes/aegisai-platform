"""
AegisAI — DLP Guardrail Component

Implements the Guardrail protocol for Data Loss Prevention, coordinating
SecretDetector, CredentialDetector, and PIIDetector with the DLPRedactionService.
"""

from __future__ import annotations

import time
from typing import Any, ClassVar

from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.contracts import Guardrail
from aegisai.guardrails.decisions import GuardrailDecisionRecord
from aegisai.guardrails.detectors.base import DLPDetector, DLPFinding, FindingCategory
from aegisai.guardrails.detectors.credentials import CredentialDetector
from aegisai.guardrails.detectors.pii import PIIDetector
from aegisai.guardrails.detectors.secrets import SecretDetector
from aegisai.guardrails.enums import (
    ActionType,
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    SubjectType,
)
from aegisai.guardrails.transformations.redact import DLPRedactionService


class DLPGuard(Guardrail):
    """Guardrail component scanning payloads for secrets, credentials, and PII."""

    NAME: ClassVar[str] = "dlp_guard"
    MAX_SCAN_BYTES: ClassVar[int] = 32_768  # 32 KB maximum scan boundary

    def __init__(
        self,
        detectors: list[DLPDetector] | None = None,
        redaction_service: DLPRedactionService | None = None,
        max_scan_bytes: int = MAX_SCAN_BYTES,
    ) -> None:
        self._detectors = detectors or [
            SecretDetector(),
            CredentialDetector(),
            PIIDetector(),
        ]
        self._redaction_service = redaction_service or DLPRedactionService()
        self._max_scan_bytes = max_scan_bytes

    @property
    def guard_type(self) -> GuardrailType:
        return GuardrailType.DLP

    @property
    def name(self) -> str:
        return self.NAME

    def _detect_all(self, text: str, subject_type: SubjectType) -> list[DLPFinding]:
        """Run all configured DLP detectors against text."""
        findings: list[DLPFinding] = []
        # Enforce max scan payload limit
        scan_text = text[: self._max_scan_bytes]
        for detector in self._detectors:
            findings.extend(detector.detect(scan_text, subject_type=subject_type))
        return findings

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        """Evaluate payload for sensitive data and return policy decision record."""
        start_ns = time.perf_counter_ns()

        if not isinstance(payload, str):
            payload_str = str(payload) if payload is not None else ""
        else:
            payload_str = payload

        findings = self._detect_all(payload_str, subject_type=subject_type)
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
                reason_code="DLP_NO_SENSITIVE_DATA_DETECTED",
                subject_type=subject_type,
                action_type=ActionType.READ,
                latency_ms=latency_ms,
                violation_metadata={"findings_count": 0},
            )

        # Determine highest severity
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

        has_secrets = any(f.finding_type.category == FindingCategory.SECRET for f in findings)
        has_creds = any(f.finding_type.category == FindingCategory.CREDENTIAL for f in findings)

        reason_code = (
            "DLP_SECRET_DETECTED"
            if has_secrets
            else ("DLP_CREDENTIAL_DETECTED" if has_creds else "DLP_PII_DETECTED")
        )

        # Check context metadata for explicit policy rule override
        rule_action = (
            context.metadata.get("rule_action") or context.metadata.get("dlp_action") or ""
        ).lower()

        # Sanitize if policy requests it, or if findings are non-critical PII (e.g., email, phone)
        is_non_critical_pii = (
            not has_secrets
            and not has_creds
            and highest_severity in {GuardrailSeverity.LOW, GuardrailSeverity.MEDIUM}
        )

        if rule_action == "sanitize" or (is_non_critical_pii and rule_action != "block"):
            transform = self._redaction_service.redact(payload_str, findings)
            return GuardrailDecisionRecord(
                guard_type=self.guard_type,
                guard_name=self.name,
                policy_id=context.policy_id,
                policy_version=context.policy_version,
                policy_checksum=context.policy_checksum,
                decision=GuardrailDecision.SANITIZE,
                severity=highest_severity,
                reason_code=reason_code,
                subject_type=subject_type,
                action_type=ActionType.READ,
                transformation=transform,
                latency_ms=latency_ms,
                violation_metadata={
                    "findings_count": len(findings),
                    "types": list({f.finding_type.value for f in findings}),
                },
            )

        if rule_action == "flag":
            return GuardrailDecisionRecord(
                guard_type=self.guard_type,
                guard_name=self.name,
                policy_id=context.policy_id,
                policy_version=context.policy_version,
                policy_checksum=context.policy_checksum,
                decision=GuardrailDecision.FLAG,
                severity=highest_severity,
                reason_code=reason_code,
                subject_type=subject_type,
                action_type=ActionType.READ,
                latency_ms=latency_ms,
                violation_metadata={
                    "findings_count": len(findings),
                    "types": list({f.finding_type.value for f in findings}),
                },
            )

        # Default for Critical/High secrets & credentials is BLOCK
        return GuardrailDecisionRecord(
            guard_type=self.guard_type,
            guard_name=self.name,
            policy_id=context.policy_id,
            policy_version=context.policy_version,
            policy_checksum=context.policy_checksum,
            decision=GuardrailDecision.BLOCK,
            severity=highest_severity,
            reason_code=reason_code,
            subject_type=subject_type,
            action_type=ActionType.READ,
            latency_ms=latency_ms,
            violation_metadata={
                "findings_count": len(findings),
                "types": list({f.finding_type.value for f in findings}),
            },
        )
