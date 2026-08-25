"""
AegisAI — Output Guardrail Component

Implements the Guardrail protocol for candidate model response evaluation, coordinating
DLP detection, redaction transformations, and grounding audit via CitationVerifier.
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
from aegisai.rag.citation_verifier import CitationVerifier
from aegisai.rag.types import ScoredChunk


class OutputGuard(Guardrail):
    """Guardrail component inspecting outgoing model responses for DLP and citation validity."""

    NAME: ClassVar[str] = "output_guard"
    MAX_SCAN_BYTES: ClassVar[int] = 32_768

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
        self._redactor = redaction_service or DLPRedactionService()
        self._max_scan_bytes = max_scan_bytes

    @property
    def guard_type(self) -> GuardrailType:
        return GuardrailType.OUTPUT

    @property
    def name(self) -> str:
        return self.NAME

    def _detect_all(self, text: str, subject_type: SubjectType) -> list[DLPFinding]:
        scan_text = text[: self._max_scan_bytes]
        all_findings: list[DLPFinding] = []
        for detector in self._detectors:
            findings = detector.detect(scan_text, subject_type=subject_type)
            all_findings.extend(findings)
        return all_findings

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        """Evaluate model output for sensitive data leaks and citation fidelity."""
        start_ns = time.perf_counter_ns()

        answer_str: str = ""
        retrieved_chunks: list[ScoredChunk] | None = None

        if isinstance(payload, dict):
            answer_str = str(payload.get("answer", ""))
            retrieved_chunks = payload.get("retrieved_chunks")
        elif isinstance(payload, str):
            answer_str = payload
        else:
            answer_str = str(payload) if payload is not None else ""

        # 1. DLP Scan across all configured detectors
        dlp_findings = self._detect_all(answer_str, subject_type=subject_type)
        latency_ms = max(0, int((time.perf_counter_ns() - start_ns) / 1_000_000))

        if dlp_findings:
            highest_severity = max(
                (f.severity for f in dlp_findings),
                key=lambda s: {
                    GuardrailSeverity.CRITICAL: 5,
                    GuardrailSeverity.HIGH: 4,
                    GuardrailSeverity.MEDIUM: 3,
                    GuardrailSeverity.LOW: 2,
                    GuardrailSeverity.INFO: 1,
                }.get(s, 0),
            )

            has_secrets = any(
                f.finding_type.category == FindingCategory.SECRET for f in dlp_findings
            )
            has_creds = any(
                f.finding_type.category == FindingCategory.CREDENTIAL for f in dlp_findings
            )
            is_non_critical_pii = (
                not has_secrets
                and not has_creds
                and highest_severity in {GuardrailSeverity.LOW, GuardrailSeverity.MEDIUM}
            )

            rule_action = (
                context.metadata.get("rule_action") or context.metadata.get("output_action") or ""
            ).lower()

            if rule_action == "sanitize" or (is_non_critical_pii and rule_action != "block"):
                transform_res = self._redactor.redact(answer_str, dlp_findings)
                return GuardrailDecisionRecord(
                    guard_type=self.guard_type,
                    guard_name=self.name,
                    policy_id=context.policy_id,
                    policy_version=context.policy_version,
                    policy_checksum=context.policy_checksum,
                    decision=GuardrailDecision.SANITIZE,
                    severity=highest_severity,
                    reason_code="OUTPUT_DLP_SANITIZED",
                    subject_type=subject_type,
                    action_type=ActionType.READ,
                    transformation=transform_res,
                    latency_ms=latency_ms,
                    violation_metadata={
                        "findings_count": len(dlp_findings),
                        "categories": list({f.finding_type.category.value for f in dlp_findings}),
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
                    reason_code="OUTPUT_DLP_FLAGGED",
                    subject_type=subject_type,
                    action_type=ActionType.READ,
                    latency_ms=latency_ms,
                    violation_metadata={"findings_count": len(dlp_findings)},
                )

            return GuardrailDecisionRecord(
                guard_type=self.guard_type,
                guard_name=self.name,
                policy_id=context.policy_id,
                policy_version=context.policy_version,
                policy_checksum=context.policy_checksum,
                decision=GuardrailDecision.BLOCK,
                severity=highest_severity,
                reason_code="OUTPUT_DLP_VIOLATION",
                subject_type=subject_type,
                action_type=ActionType.READ,
                latency_ms=latency_ms,
                violation_metadata={"findings_count": len(dlp_findings)},
            )

        # 2. Citation Verification (if retrieved chunks are present)
        if retrieved_chunks is not None:
            normalized_chunks: list[ScoredChunk] = []
            for chk in retrieved_chunks:
                if isinstance(chk, ScoredChunk):
                    normalized_chunks.append(chk)
                elif isinstance(chk, dict):
                    normalized_chunks.append(ScoredChunk.model_validate(chk))
            verification_report = CitationVerifier.verify(answer_str, normalized_chunks)

            if (
                verification_report.invalid_citations_count > 0
                or verification_report.grounding_status == "hallucinated"
            ):
                return GuardrailDecisionRecord(
                    guard_type=self.guard_type,
                    guard_name=self.name,
                    policy_id=context.policy_id,
                    policy_version=context.policy_version,
                    policy_checksum=context.policy_checksum,
                    decision=GuardrailDecision.BLOCK,
                    severity=GuardrailSeverity.HIGH,
                    reason_code="OUTPUT_CITATION_INVALID",
                    subject_type=subject_type,
                    action_type=ActionType.READ,
                    latency_ms=latency_ms,
                    violation_metadata={
                        "invalid_citations_count": verification_report.invalid_citations_count,
                        "grounding_status": verification_report.grounding_status,
                    },
                )

            if verification_report.grounding_status == "unsupported":
                return GuardrailDecisionRecord(
                    guard_type=self.guard_type,
                    guard_name=self.name,
                    policy_id=context.policy_id,
                    policy_version=context.policy_version,
                    policy_checksum=context.policy_checksum,
                    decision=GuardrailDecision.FLAG,
                    severity=GuardrailSeverity.MEDIUM,
                    reason_code="OUTPUT_CLAIM_UNSUPPORTED",
                    subject_type=subject_type,
                    action_type=ActionType.READ,
                    latency_ms=latency_ms,
                    violation_metadata={"grounding_status": "unsupported"},
                )

        return GuardrailDecisionRecord(
            guard_type=self.guard_type,
            guard_name=self.name,
            policy_id=context.policy_id,
            policy_version=context.policy_version,
            policy_checksum=context.policy_checksum,
            decision=GuardrailDecision.ALLOW,
            severity=GuardrailSeverity.INFO,
            reason_code="OUTPUT_PASSED_ALL_CHECKS",
            subject_type=subject_type,
            action_type=ActionType.READ,
            latency_ms=latency_ms,
            violation_metadata={"findings_count": 0},
        )
