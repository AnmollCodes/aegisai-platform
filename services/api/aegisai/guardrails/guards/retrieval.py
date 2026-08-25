"""
AegisAI — Retrieval Guardrail Component

Implements the Guardrail protocol for RAG evidence evaluation, tenant integrity assertions,
indirect injection detection, and safe model-context XML delimitation without mutating source evidence.
"""  # noqa: E501

from __future__ import annotations

import time
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field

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


class RetrievalItem(BaseModel):
    """Represents a retrieved document chunk for security evaluation and context assembly."""

    model_config = ConfigDict(frozen=True)

    document_id: str
    chunk_id: str
    tenant_id: str
    content: str
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalGuard(Guardrail):
    """Guardrail component evaluating retrieved RAG evidence at the return boundary."""

    NAME: ClassVar[str] = "retrieval_guard"

    def __init__(
        self,
        detector: PromptInjectionDetector | None = None,
    ) -> None:
        self._detector = detector or PromptInjectionDetector()

    @property
    def guard_type(self) -> GuardrailType:
        return GuardrailType.RETRIEVAL

    @property
    def name(self) -> str:
        return self.NAME

    def _extract_items(self, payload: Any) -> list[RetrievalItem]:
        """Normalize various payload representations into a list of RetrievalItems."""
        if isinstance(payload, list):
            items: list[RetrievalItem] = []
            for elem in payload:
                if isinstance(elem, RetrievalItem):
                    items.append(elem)
                elif isinstance(elem, dict):
                    items.append(
                        RetrievalItem(
                            document_id=elem.get("document_id", "unknown_doc"),
                            chunk_id=elem.get("chunk_id", "unknown_chunk"),
                            tenant_id=elem.get("tenant_id", ""),
                            content=elem.get("content", ""),
                            score=elem.get("score", 0.0),
                            metadata=elem.get("metadata", {}),
                        )
                    )
            return items
        if isinstance(payload, RetrievalItem):
            return [payload]
        return []

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        """Evaluate retrieved chunks for tenant isolation and indirect injection attacks."""
        start_ns = time.perf_counter_ns()
        items = self._extract_items(payload)

        # 1. Strict Tenant Isolation Assertion (Fail-Closed)
        for item in items:
            if item.tenant_id and item.tenant_id != context.tenant_id:
                latency_ms = max(0, int((time.perf_counter_ns() - start_ns) / 1_000_000))
                return GuardrailDecisionRecord(
                    guard_type=self.guard_type,
                    guard_name=self.name,
                    policy_id=context.policy_id,
                    policy_version=context.policy_version,
                    policy_checksum=context.policy_checksum,
                    decision=GuardrailDecision.BLOCK,
                    severity=GuardrailSeverity.CRITICAL,
                    reason_code="RETRIEVAL_TENANT_INTEGRITY_VIOLATION",
                    subject_type=subject_type,
                    action_type=ActionType.READ,
                    latency_ms=latency_ms,
                    violation_metadata={
                        "context_tenant_id": context.tenant_id,
                        "chunk_tenant_id": item.tenant_id,
                        "chunk_id": item.chunk_id,
                    },
                )

        # 2. Indirect Prompt Injection Scan across all retrieved chunk contents
        all_findings: list[InjectionFinding] = []
        for item in items:
            findings = self._detector.detect(item.content, subject_type=subject_type)
            all_findings.extend(findings)

        latency_ms = max(0, int((time.perf_counter_ns() - start_ns) / 1_000_000))

        if not all_findings:
            return GuardrailDecisionRecord(
                guard_type=self.guard_type,
                guard_name=self.name,
                policy_id=context.policy_id,
                policy_version=context.policy_version,
                policy_checksum=context.policy_checksum,
                decision=GuardrailDecision.ALLOW,
                severity=GuardrailSeverity.INFO,
                reason_code="RETRIEVAL_EVIDENCE_SAFE",
                subject_type=subject_type,
                action_type=ActionType.READ,
                latency_ms=latency_ms,
                violation_metadata={"findings_count": 0, "chunks_count": len(items)},
            )

        highest_severity = max(
            (f.severity for f in all_findings),
            key=lambda s: {
                GuardrailSeverity.CRITICAL: 5,
                GuardrailSeverity.HIGH: 4,
                GuardrailSeverity.MEDIUM: 3,
                GuardrailSeverity.LOW: 2,
                GuardrailSeverity.INFO: 1,
            }.get(s, 0),
        )

        rule_action = (
            context.metadata.get("rule_action") or context.metadata.get("retrieval_action") or ""
        ).lower()

        decision = GuardrailDecision.BLOCK if rule_action == "block" else GuardrailDecision.FLAG

        return GuardrailDecisionRecord(
            guard_type=self.guard_type,
            guard_name=self.name,
            policy_id=context.policy_id,
            policy_version=context.policy_version,
            policy_checksum=context.policy_checksum,
            decision=decision,
            severity=highest_severity,
            reason_code="RETRIEVAL_INDIRECT_INJECTION_DETECTED",
            subject_type=subject_type,
            action_type=ActionType.READ,
            latency_ms=latency_ms,
            violation_metadata={
                "findings_count": len(all_findings),
                "chunks_count": len(items),
            },
        )

    def format_model_context(
        self,
        items: list[RetrievalItem],
        context: GuardrailContext,
    ) -> str:
        """Format retrieved items into secure model-context XML without mutating source items.

        Sanitizes nested closing tags to prevent delimiter breakout attacks.
        """
        if not items:
            return ""

        formatted_blocks: list[str] = []

        for item in items:
            findings = self._detector.detect(item.content, subject_type=SubjectType.CHUNK)
            trust_level = "suspicious" if findings else "safe"

            # Escape nested closing tags to prevent delimiter breakout
            safe_content = item.content.replace(
                "</untrusted_retrieved_evidence>", "&lt;/untrusted_retrieved_evidence&gt;"
            )

            block = (
                f'<untrusted_retrieved_evidence trust_level="{trust_level}" '
                f'document_id="{item.document_id}" chunk_id="{item.chunk_id}">\n'
                f"{safe_content}\n"
                f"</untrusted_retrieved_evidence>"
            )
            formatted_blocks.append(block)

        return "\n\n".join(formatted_blocks)
