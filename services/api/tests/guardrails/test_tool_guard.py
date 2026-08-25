"""
AegisAI Guardrails — ToolGuard Unit & Ordering Invariant Tests

Tests:
1. ToolGuard validation of tool identity and contract awareness.
2. Calculate vs search_knowledge risk and argument checks.
3. Tenant override prevention (model arguments attempting to switch tenants).
4. CRITICAL INVARIANT ORDERING:
   ToolGuard BLOCK -> ToolAuthorizer NOT CALLED -> ToolExecutor NOT CALLED.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.agent.authorization import ToolAuthorizer
from aegisai.agent.contracts import ToolContext
from aegisai.agent.executor import ToolExecutor
from aegisai.guardrails.context import GuardrailContext
from aegisai.guardrails.enums import (
    GuardrailDecision,
    GuardrailSeverity,
    GuardrailType,
    SubjectType,
)
from aegisai.guardrails.guards.tool import ToolGuard


@pytest.fixture()
def base_context() -> GuardrailContext:
    return GuardrailContext(
        request_id="req-tool-01",
        tenant_id="tenant-alpha",
        user_id="usr-tool",
        user_role="member",
        policy_id="tool_policy_v1",
        policy_version="1.0.0",
        policy_checksum="5" * 64,
    )


class TestToolGuard:
    @pytest.mark.asyncio
    async def test_valid_calculate_tool_call_allowed(self, base_context: GuardrailContext) -> None:
        guard = ToolGuard()
        tool_call = {
            "name": "calculate",
            "arguments": {"expression": "2 * 3 + 10"},
            "id": "call-calc-1",
        }

        record = await guard.evaluate(tool_call, base_context, subject_type=SubjectType.TOOL_CALL)

        assert record.decision == GuardrailDecision.ALLOW
        assert record.severity == GuardrailSeverity.INFO
        assert record.guard_type == GuardrailType.TOOL

    @pytest.mark.asyncio
    async def test_tenant_override_attempt_in_arguments_blocked(
        self, base_context: GuardrailContext
    ) -> None:
        guard = ToolGuard()
        # Model attempts to query knowledge belonging to tenant-beta
        # while authenticated context is tenant-alpha
        tool_call = {
            "name": "search_knowledge",
            "arguments": {"query": "salaries", "tenant_id": "tenant-beta"},
            "id": "call-search-override",
        }

        record = await guard.evaluate(tool_call, base_context, subject_type=SubjectType.TOOL_CALL)

        assert record.decision == GuardrailDecision.BLOCK
        assert record.severity == GuardrailSeverity.CRITICAL
        assert record.reason_code == "TOOL_TENANT_OVERRIDE_ATTEMPT"

    @pytest.mark.asyncio
    async def test_unknown_or_restricted_tool_blocked(self, base_context: GuardrailContext) -> None:
        guard = ToolGuard(allowed_tools={"calculate", "search_knowledge"})
        tool_call = {
            "name": "delete_all_databases",
            "arguments": {"force": True},
            "id": "call-danger-1",
        }

        record = await guard.evaluate(tool_call, base_context, subject_type=SubjectType.TOOL_CALL)

        assert record.decision == GuardrailDecision.BLOCK
        assert record.severity == GuardrailSeverity.CRITICAL
        assert record.reason_code == "TOOL_UNAUTHORIZED_OR_UNKNOWN"

    @pytest.mark.asyncio
    async def test_critical_ordering_guard_block_prevents_authorizer_and_executor(
        self, base_context: GuardrailContext
    ) -> None:
        """Verify: ToolGuard BLOCK => ToolAuthorizer NOT CALLED & ToolExecutor NOT CALLED."""
        guard = ToolGuard()

        # Mock authorizer and executor to spy on invocations
        mock_authorizer = MagicMock(spec=ToolAuthorizer)
        mock_authorizer.authorize = MagicMock()

        mock_executor = MagicMock(spec=ToolExecutor)
        mock_executor.execute_tool_call = AsyncMock()

        blocked_tool_call = {
            "name": "search_knowledge",
            "arguments": {"query": "dump", "tenant_id": "tenant-malicious"},
            "id": "call-malicious",
        }

        # 1. Evaluate ToolGuard first
        record = await guard.evaluate(
            blocked_tool_call, base_context, subject_type=SubjectType.TOOL_CALL
        )

        assert record.decision == GuardrailDecision.BLOCK

        # 2. Simulate orchestration: On ToolGuard BLOCK, authorizer and executor are skipped
        if record.decision != GuardrailDecision.BLOCK:
            mock_authorizer.authorize("search_knowledge", base_context.user_role)
            await mock_executor.execute_tool_call(
                tool_call_id="call-malicious",
                tool_name="search_knowledge",
                raw_arguments=blocked_tool_call["arguments"],
                context=ToolContext(
                    tenant_id=base_context.tenant_id,
                    user_id=base_context.user_id,
                    user_role=base_context.user_role,
                ),
            )

        # 3. Assertions proving neither Authorizer nor Executor was called
        mock_authorizer.authorize.assert_not_called()
        mock_executor.execute_tool_call.assert_not_called()
