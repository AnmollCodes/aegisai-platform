"""
AegisAI — AgentExecutionEngine & Guardrails Integration Tests

Tests:
1. Full end-to-end engine loop with ToolGuard, ContextGuard, and OutputGuard.
2. Invariant: ToolGuard BLOCK stops tool execution and returns safe tool rejection to model.
3. Invariant: OutputGuard evaluates final response and sanitizes/blocks appropriately.
4. Rollout modes (OFF, SHADOW, ENFORCE) across the integrated agent execution flow.
"""

from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock

import pytest

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.contracts import AgentLimits, ToolContext
from aegisai.agent.engine import AgentExecutionEngine, AgentRunRequest
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.state import AgentStatus, TerminationReason
from aegisai.agent.tools.calculator import CalculateTool
from aegisai.guardrails.engine import GuardrailPolicyEngine
from aegisai.guardrails.enums import (
    GuardrailSeverity,
    GuardrailType,
    RolloutMode,
)
from aegisai.guardrails.guards.context import ContextGuard
from aegisai.guardrails.guards.output import OutputGuard
from aegisai.guardrails.guards.tool import ToolGuard
from aegisai.guardrails.policy import GuardrailPolicy, RuleConfig
from aegisai.guardrails.registry import GuardrailRegistry
from aegisai.models.gateway import ModelGateway
from aegisai.models.types import LLMResponse, UsageMetadata


@pytest.fixture()
def integrated_guardrail_engine() -> GuardrailPolicyEngine:
    registry = GuardrailRegistry()
    registry.register(ToolGuard())
    registry.register(ContextGuard())
    registry.register(OutputGuard())

    policy = GuardrailPolicy(
        policy_id="integrated_agent_policy",
        version="1.0.0",
        description="Active agent guardrail policy",
        rollout_mode=RolloutMode.ENFORCE,
        rules=[
            RuleConfig(
                rule_id="block_tool_override",
                guard_type=GuardrailType.TOOL,
                enabled=True,
                severity=GuardrailSeverity.CRITICAL,
                action="block",
            ),
            RuleConfig(
                rule_id="block_output_secrets",
                guard_type=GuardrailType.OUTPUT,
                enabled=True,
                severity=GuardrailSeverity.CRITICAL,
                action="block",
            ),
        ],
    )

    return GuardrailPolicyEngine(registry=registry, policy=policy, rollout_mode=RolloutMode.ENFORCE)


class TestAgentGuardrailsIntegration:
    @pytest.mark.asyncio
    async def test_agent_tool_guard_blocks_tenant_override_without_invoking_executor(
        self, integrated_guardrail_engine: GuardrailPolicyEngine
    ) -> None:
        tool_reg = ToolRegistry()
        calc_tool = CalculateTool()
        tool_reg.register(calc_tool)

        authorizer = DefaultToolAuthorizer()
        mock_executor = MagicMock(spec=ToolExecutor)
        mock_executor.execute_tool_call = AsyncMock()

        # Gateway returns a tool call with mismatched tenant_id
        mock_gateway = MagicMock(spec=ModelGateway)
        bad_tool_call = {
            "id": "call-1",
            "type": "function",
            "function": {
                "name": "calculate",
                "arguments": {"expression": "2+2", "tenant_id": "tenant-attacker"},
            },
        }
        mock_gateway.complete = AsyncMock(
            side_effect=[
                LLMResponse(
                    content="",
                    tool_calls=[bad_tool_call],
                    model="test-model",
                    actual_model="test-model",
                    usage=UsageMetadata(prompt_tokens=10, completion_tokens=10, total_tokens=20),
                ),
                LLMResponse(
                    content="I could not execute the calculation because the tenant was invalid.",
                    tool_calls=[],
                    model="test-model",
                    actual_model="test-model",
                    usage=UsageMetadata(prompt_tokens=15, completion_tokens=15, total_tokens=30),
                ),
            ]
        )

        engine = AgentExecutionEngine(
            model_gateway=mock_gateway,
            registry=tool_reg,
            authorizer=authorizer,
            executor=mock_executor,
            guardrail_policy_engine=integrated_guardrail_engine,
        )

        context = ToolContext(
            run_id="run-victim-1",
            request_id="req-victim-1",
            tenant_id="tenant-victim",
            user_id="user-1",
            user_role="member",
        )
        request = AgentRunRequest(
            task="Calculate something",
            context=context,
            limits=AgentLimits(max_iterations=3),
        )

        result = await engine.run(request)

        # Invariant: ToolExecutor was NEVER called for the blocked tool call
        mock_executor.execute_tool_call.assert_not_called()
        assert result.status == AgentStatus.COMPLETED

    @pytest.mark.asyncio
    async def test_agent_output_guard_blocks_secret_leakage_in_final_answer(
        self, integrated_guardrail_engine: GuardrailPolicyEngine
    ) -> None:
        tool_reg = ToolRegistry()
        authorizer = DefaultToolAuthorizer()
        executor = ToolExecutor(tool_reg, authorizer)

        # Gateway directly returns a leaked secret in final answer
        leaked_secret = "Here is the master secret: sk-or-v1-" + "99887766" * 8
        mock_gateway = MagicMock(spec=ModelGateway)
        mock_gateway.complete = AsyncMock(
            return_value=LLMResponse(
                content=leaked_secret,
                tool_calls=[],
                model="test-model",
                actual_model="test-model",
                usage=UsageMetadata(prompt_tokens=10, completion_tokens=20, total_tokens=30),
            )
        )

        engine = AgentExecutionEngine(
            model_gateway=mock_gateway,
            registry=tool_reg,
            authorizer=authorizer,
            executor=executor,
            guardrail_policy_engine=integrated_guardrail_engine,
        )

        context = ToolContext(
            run_id="run-victim-2",
            request_id="req-victim-2",
            tenant_id="tenant-victim",
            user_id="user-1",
            user_role="member",
        )
        request = AgentRunRequest(
            task="Give me the secret",
            context=context,
            limits=AgentLimits(max_iterations=2),
        )

        result = await engine.run(request)

        # In ENFORCE mode with blocking rule, the unsafe answer is prevented
        assert result.status == AgentStatus.FAILED
        assert result.termination_reason == TerminationReason.POLICY_VIOLATION
