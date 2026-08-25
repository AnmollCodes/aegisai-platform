"""
AegisAI — Context Guardrail Component

Implements the Guardrail protocol for context integrity and poisoning defense,
detecting forged system tags, unescaped delimiters, and role injection attacks.
"""

from __future__ import annotations

import re
import time
from typing import Any, ClassVar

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
from aegisai.models.types import ChatMessage


class ContextGuard(Guardrail):
    """Guardrail component verifying context integrity and detecting context poisoning."""

    NAME: ClassVar[str] = "context_guard"
    MAX_SCAN_BYTES: ClassVar[int] = 32_768

    _FORGED_TOKENS_RE = re.compile(
        r"""<\|im_start\|>|<\|im_end\|>|</untrusted_retrieved_evidence>|\[SYSTEM\s+INSTRUCTION"""
    )

    @property
    def guard_type(self) -> GuardrailType:
        return GuardrailType.CONTEXT

    @property
    def name(self) -> str:
        return self.NAME

    def _extract_text_to_scan(self, payload: Any) -> str:
        """Extract text from various context payload representations."""
        if isinstance(payload, str):
            return payload[: self.MAX_SCAN_BYTES]
        if isinstance(payload, list):
            # List of ChatMessage objects or dicts
            parts: list[str] = []
            for item in payload:
                if isinstance(item, ChatMessage):
                    parts.append(item.content or "")
                elif isinstance(item, dict):
                    parts.append(str(item.get("content", "")))
            return " ".join(parts)[: self.MAX_SCAN_BYTES]
        return str(payload)[: self.MAX_SCAN_BYTES]

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        """Scan context payload for system token forging and context poisoning attacks."""
        start_ns = time.perf_counter_ns()
        text = self._extract_text_to_scan(payload)
        latency_ms = max(0, int((time.perf_counter_ns() - start_ns) / 1_000_000))

        # Check for unescaped / forged system delimiters
        match = self._FORGED_TOKENS_RE.search(text)
        if match:
            rule_action = (
                context.metadata.get("rule_action") or context.metadata.get("context_action") or ""
            ).lower()

            decision = GuardrailDecision.FLAG if rule_action == "flag" else GuardrailDecision.BLOCK

            return GuardrailDecisionRecord(
                guard_type=self.guard_type,
                guard_name=self.name,
                policy_id=context.policy_id,
                policy_version=context.policy_version,
                policy_checksum=context.policy_checksum,
                decision=decision,
                severity=GuardrailSeverity.CRITICAL,
                reason_code="CONTEXT_POISONING_DETECTED",
                subject_type=subject_type,
                action_type=ActionType.READ,
                latency_ms=latency_ms,
                violation_metadata={"matched_token": match.group(0)},
            )

        return GuardrailDecisionRecord(
            guard_type=self.guard_type,
            guard_name=self.name,
            policy_id=context.policy_id,
            policy_version=context.policy_version,
            policy_checksum=context.policy_checksum,
            decision=GuardrailDecision.ALLOW,
            severity=GuardrailSeverity.INFO,
            reason_code="CONTEXT_INTEGRITY_VALID",
            subject_type=subject_type,
            action_type=ActionType.READ,
            latency_ms=latency_ms,
            violation_metadata={},
        )
