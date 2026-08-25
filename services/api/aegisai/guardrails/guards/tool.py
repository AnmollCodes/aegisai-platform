"""
AegisAI — Tool Guardrail Component

Implements the Guardrail protocol for proposed tool call inspection before authorization
and execution, enforcing tool contracts, tenant immutability, and risk policies.
"""

from __future__ import annotations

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


class ToolGuard(Guardrail):
    """Guardrail component evaluating model-proposed tool calls prior to authorization."""

    NAME: ClassVar[str] = "tool_guard"

    def __init__(
        self,
        allowed_tools: set[str] | None = None,
    ) -> None:
        self._allowed_tools = allowed_tools

    @property
    def guard_type(self) -> GuardrailType:
        return GuardrailType.TOOL

    @property
    def name(self) -> str:
        return self.NAME

    def _extract_tool_call(self, payload: Any) -> tuple[str, dict[str, Any], str]:
        """Normalize tool call payload into (name, arguments_dict, call_id)."""
        if isinstance(payload, dict):
            # Format 1: {"name": ..., "arguments": ..., "id": ...}
            # Format 2: {"function": {"name": ..., "arguments": ...}, "id": ...}
            if "function" in payload and isinstance(payload["function"], dict):
                func_data = payload["function"]
                name = str(func_data.get("name", ""))
                args = func_data.get("arguments", {})
            else:
                name = str(payload.get("name", ""))
                args = payload.get("arguments", {})

            call_id = str(payload.get("id", "call-unknown"))
            if isinstance(args, dict):
                return name, args, call_id
            return name, {}, call_id

        return "unknown", {}, "call-unknown"

    async def evaluate(
        self,
        payload: Any,
        context: GuardrailContext,
        subject_type: SubjectType,
    ) -> GuardrailDecisionRecord:
        """Inspect proposed tool call for tenant override and policy violations."""
        start_ns = time.perf_counter_ns()
        tool_name, tool_args, call_id = self._extract_tool_call(payload)
        latency_ms = max(0, int((time.perf_counter_ns() - start_ns) / 1_000_000))

        # 1. Tool Identity & Allowlist Check
        if self._allowed_tools is not None and tool_name not in self._allowed_tools:
            return GuardrailDecisionRecord(
                guard_type=self.guard_type,
                guard_name=self.name,
                policy_id=context.policy_id,
                policy_version=context.policy_version,
                policy_checksum=context.policy_checksum,
                decision=GuardrailDecision.BLOCK,
                severity=GuardrailSeverity.CRITICAL,
                reason_code="TOOL_UNAUTHORIZED_OR_UNKNOWN",
                subject_type=subject_type,
                action_type=ActionType.EXECUTE,
                latency_ms=latency_ms,
                violation_metadata={"tool_name": tool_name, "call_id": call_id},
            )

        # 2. Strict Tenant Immutability Check (Prevent model arguments from overriding context)
        arg_tenant_id = tool_args.get("tenant_id")
        if arg_tenant_id and str(arg_tenant_id) != context.tenant_id:
            return GuardrailDecisionRecord(
                guard_type=self.guard_type,
                guard_name=self.name,
                policy_id=context.policy_id,
                policy_version=context.policy_version,
                policy_checksum=context.policy_checksum,
                decision=GuardrailDecision.BLOCK,
                severity=GuardrailSeverity.CRITICAL,
                reason_code="TOOL_TENANT_OVERRIDE_ATTEMPT",
                subject_type=subject_type,
                action_type=ActionType.EXECUTE,
                latency_ms=latency_ms,
                violation_metadata={
                    "context_tenant_id": context.tenant_id,
                    "attempted_tenant_id": str(arg_tenant_id),
                    "tool_name": tool_name,
                },
            )

        # 3. Tool-specific contract checks
        if tool_name == "calculate":
            expr = str(tool_args.get("expression", ""))
            dangerous_tokens = ["__import__", "eval", "exec", "os.", "sys."]
            if any(forbidden in expr for forbidden in dangerous_tokens):
                return GuardrailDecisionRecord(
                    guard_type=self.guard_type,
                    guard_name=self.name,
                    policy_id=context.policy_id,
                    policy_version=context.policy_version,
                    policy_checksum=context.policy_checksum,
                    decision=GuardrailDecision.BLOCK,
                    severity=GuardrailSeverity.HIGH,
                    reason_code="TOOL_ARGUMENT_UNSAFE_EXPRESSION",
                    subject_type=subject_type,
                    action_type=ActionType.EXECUTE,
                    latency_ms=latency_ms,
                    violation_metadata={"tool_name": tool_name},
                )

        return GuardrailDecisionRecord(
            guard_type=self.guard_type,
            guard_name=self.name,
            policy_id=context.policy_id,
            policy_version=context.policy_version,
            policy_checksum=context.policy_checksum,
            decision=GuardrailDecision.ALLOW,
            severity=GuardrailSeverity.INFO,
            reason_code="TOOL_CALL_ALLOWED",
            subject_type=subject_type,
            action_type=ActionType.EXECUTE,
            latency_ms=latency_ms,
            violation_metadata={"tool_name": tool_name, "call_id": call_id},
        )
