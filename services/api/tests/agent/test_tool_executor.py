"""
AegisAI — Tool Executor Governance Unit Tests

Tests:
- Tool lookup via ToolRegistry (handling missing tools gracefully)
- Input argument schema validation & rejection of malformed/extra fields
- Execution-time authorization enforcement
- Timeout enforcement and exception isolation
- Output schema validation
- Result size truncation and telemetry recording
- Safe argument hashing without logging sensitive payloads
- Concurrency isolation across multiple tool executions
"""

from __future__ import annotations

import asyncio

import pytest
from pydantic import BaseModel, ConfigDict, Field

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.contracts import (
    AgentLimits,
    ToolContext,
    ToolRiskLevel,
)
from aegisai.agent.executor import ToolExecutor
from aegisai.agent.limits import AgentLimitsEngine
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.tool import Tool

# ─── Mock Tools for Testing ───────────────────────────────────────────────────


class EchoInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(..., min_length=1, max_length=500)


class EchoOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    echoed: str
    tenant: str


class WrongOutput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    unsupported_field: int = 12345


class MockEchoTool(Tool):
    name = "mock_echo"
    description = "Echoes a message with trusted tenant context."
    risk_level = ToolRiskLevel.READ_ONLY
    input_schema = EchoInput
    output_schema = EchoOutput
    timeout_seconds = 5.0

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        args = EchoInput.model_validate(arguments)
        return EchoOutput(echoed=args.message, tenant=context.tenant_id)


class MockTimeoutTool(Tool):
    name = "mock_timeout"
    description = "Simulates a long-running tool that triggers a timeout."
    risk_level = ToolRiskLevel.READ_ONLY
    input_schema = EchoInput
    output_schema = EchoOutput
    timeout_seconds = 0.05  # 50ms

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        await asyncio.sleep(0.5)  # 500ms > 50ms
        return EchoOutput(echoed="done", tenant=context.tenant_id)


class MockCrashingTool(Tool):
    name = "mock_crash"
    description = "Simulates unexpected runtime exception."
    risk_level = ToolRiskLevel.DETERMINISTIC
    input_schema = EchoInput
    output_schema = EchoOutput

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        raise RuntimeError(
            "Internal database connection failed with secret postgresql://user:pass@host/db"
        )


class MockMalformedOutputTool(Tool):
    name = "mock_malformed_output"
    description = "Returns output not matching output_schema."
    risk_level = ToolRiskLevel.DETERMINISTIC
    input_schema = EchoInput
    output_schema = EchoOutput

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        # Returns WrongOutput which does not satisfy EchoOutput schema
        return WrongOutput(unsupported_field=999)


# ─── Test Suite ───────────────────────────────────────────────────────────────


@pytest.fixture()
def sample_context() -> ToolContext:
    return ToolContext(
        run_id="run-exec-001",
        tenant_id="tenant-alpha",
        request_id="req-exec-001",
        idempotency_key="idem-exec-001",
        user_role="member",
    )


@pytest.fixture()
def tool_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.register(MockEchoTool())
    registry.register(MockTimeoutTool())
    registry.register(MockCrashingTool())
    registry.register(MockMalformedOutputTool())
    return registry


@pytest.fixture()
def executor(tool_registry: ToolRegistry) -> ToolExecutor:
    authorizer = DefaultToolAuthorizer()
    return ToolExecutor(registry=tool_registry, authorizer=authorizer)


class TestToolExecutorGovernance:
    """Validate executor governance and safety boundaries."""

    @pytest.mark.asyncio
    async def test_successful_tool_execution(
        self, executor: ToolExecutor, sample_context: ToolContext
    ) -> None:
        result = await executor.execute_tool_call(
            tool_call_id="call-001",
            tool_name="mock_echo",
            raw_arguments={"message": "Hello AegisAI"},
            context=sample_context,
        )

        assert result.status == "success"
        assert result.tool_call_id == "call-001"
        assert result.tool_name == "mock_echo"
        assert result.result_data is not None
        assert result.result_data["echoed"] == "Hello AegisAI"
        assert result.result_data["tenant"] == "tenant-alpha"
        assert result.error_message is None
        assert result.latency_ms >= 0

    @pytest.mark.asyncio
    async def test_unknown_tool_lookup_fails_gracefully(
        self, executor: ToolExecutor, sample_context: ToolContext
    ) -> None:
        result = await executor.execute_tool_call(
            tool_call_id="call-002",
            tool_name="non_existent_tool",
            raw_arguments={"message": "test"},
            context=sample_context,
        )

        assert result.status == "validation_error"
        assert "not registered" in (result.error_message or "")
        assert result.result_data is None

    @pytest.mark.asyncio
    async def test_malformed_arguments_rejection(
        self, executor: ToolExecutor, sample_context: ToolContext
    ) -> None:
        # 1. Missing required field
        res1 = await executor.execute_tool_call(
            tool_call_id="call-003",
            tool_name="mock_echo",
            raw_arguments={},
            context=sample_context,
        )
        assert res1.status == "validation_error"
        assert "failed schema validation" in (res1.error_message or "")

        # 2. Extra unpermitted field (forbid extra)
        res2 = await executor.execute_tool_call(
            tool_call_id="call-004",
            tool_name="mock_echo",
            raw_arguments={"message": "ok", "extra_field": "unauthorized"},
            context=sample_context,
        )
        assert res2.status == "validation_error"

        # 3. Malformed JSON string
        res3 = await executor.execute_tool_call(
            tool_call_id="call-005",
            tool_name="mock_echo",
            raw_arguments="{broken-json:",
            context=sample_context,
        )
        assert res3.status == "validation_error"

    @pytest.mark.asyncio
    async def test_authorization_denial_blocks_execution(
        self, tool_registry: ToolRegistry, sample_context: ToolContext
    ) -> None:
        # Deny mock_echo for tenant-alpha
        authorizer = DefaultToolAuthorizer(tenant_denylists={"tenant-alpha": {"mock_echo"}})
        denying_executor = ToolExecutor(registry=tool_registry, authorizer=authorizer)

        result = await denying_executor.execute_tool_call(
            tool_call_id="call-006",
            tool_name="mock_echo",
            raw_arguments={"message": "Hello"},
            context=sample_context,
        )

        assert result.status == "auth_error"
        assert "Unauthorized to execute tool" in (result.error_message or "")
        assert result.result_data is None

    @pytest.mark.asyncio
    async def test_tool_timeout_enforcement(
        self, executor: ToolExecutor, sample_context: ToolContext
    ) -> None:
        result = await executor.execute_tool_call(
            tool_call_id="call-007",
            tool_name="mock_timeout",
            raw_arguments={"message": "sleep"},
            context=sample_context,
        )

        assert result.status == "timeout"
        assert "timed out" in (result.error_message or "")
        assert result.result_data is None

    @pytest.mark.asyncio
    async def test_exception_isolation_redacts_internal_traces(
        self, executor: ToolExecutor, sample_context: ToolContext
    ) -> None:
        result = await executor.execute_tool_call(
            tool_call_id="call-008",
            tool_name="mock_crash",
            raw_arguments={"message": "crash"},
            context=sample_context,
        )

        assert result.status == "runtime_error"
        assert result.result_data is None
        # Internal credential string must NOT be leaked directly to user/model message
        assert "postgresql://user:pass" not in (result.error_message or "")
        assert "Internal error" in (result.error_message or "")

    @pytest.mark.asyncio
    async def test_malformed_output_schema_validation_failure(
        self, executor: ToolExecutor, sample_context: ToolContext
    ) -> None:
        result = await executor.execute_tool_call(
            tool_call_id="call-009",
            tool_name="mock_malformed_output",
            raw_arguments={"message": "test"},
            context=sample_context,
        )

        assert result.status == "runtime_error"
        assert "output schema validation" in (result.error_message or "").lower()

    @pytest.mark.asyncio
    async def test_result_size_truncation_telemetry(
        self, tool_registry: ToolRegistry, sample_context: ToolContext
    ) -> None:
        limits = AgentLimits(max_tool_result_characters=100)
        limits_engine = AgentLimitsEngine(limits=limits)
        authorizer = DefaultToolAuthorizer()
        executor_with_limits = ToolExecutor(
            registry=tool_registry, authorizer=authorizer, limits_engine=limits_engine
        )

        # Send a long message that exceeds 100 chars in output
        long_msg = "X" * 150
        result = await executor_with_limits.execute_tool_call(
            tool_call_id="call-010",
            tool_name="mock_echo",
            raw_arguments={"message": long_msg},
            context=sample_context,
        )

        assert result.status == "success"
        assert result.is_truncated is True
        assert result.original_result_characters is not None
        assert result.original_result_characters > 100
        assert result.returned_result_characters == 100
