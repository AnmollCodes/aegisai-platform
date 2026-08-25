"""
AegisAI — Agent Contracts and Tool Infrastructure Unit Tests

Tests:
- ToolRiskLevel enum validation
- ToolContext immutability and tenant isolation
- Tool abstract contract and schema generation
- Argument parsing, validation, and output validation
- AgentLimits configuration validation and boundary checks
- CostEstimate semantics (unknown cost is never faked as $0.00)
- Typed error hierarchy
"""

from __future__ import annotations

import json

import pytest
from pydantic import BaseModel, Field, ValidationError

from aegisai.agent.contracts import (
    AgentLimits,
    CostEstimate,
    ToolContext,
    ToolNotFoundError,
    ToolRiskLevel,
    ToolValidationError,
)
from aegisai.agent.tool import Tool, ToolExecutionResult
from aegisai.config import Settings

# ─── Test Fixtures & Dummy Models ──────────────────────────────────────────────


class SampleSearchInput(BaseModel):
    query: str = Field(..., min_length=2, max_length=200, description="Search query string")
    top_k: int = Field(default=3, ge=1, le=10, description="Result limit")


class SampleSearchOutput(BaseModel):
    results: list[str] = Field(default_factory=list)
    count: int = 0


class DummySearchTool(Tool):
    name = "search_knowledge"
    description = "Search organizational documents and knowledge base."
    version = "1.0.0"
    risk_level = ToolRiskLevel.READ_ONLY
    input_schema = SampleSearchInput
    output_schema = SampleSearchOutput
    timeout_seconds = 10.0
    has_side_effects = False

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        args = SampleSearchInput.model_validate(arguments)
        return SampleSearchOutput(
            results=[f"Result for '{args.query}' in tenant {context.tenant_id}"],
            count=1,
        )


class DummyFailingTool(Tool):
    name = "failing_tool"
    description = "Tool that throws a runtime error."
    version = "1.0.0"
    risk_level = ToolRiskLevel.DETERMINISTIC
    input_schema = SampleSearchInput
    output_schema = SampleSearchOutput

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        raise ValueError("Simulated internal tool crash")


# ─── Test Suites ──────────────────────────────────────────────────────────────


class TestToolRiskLevel:
    """Validate typed risk levels."""

    def test_all_expected_risk_levels_defined(self) -> None:
        assert str(ToolRiskLevel.READ_ONLY) == "read_only"
        assert str(ToolRiskLevel.DETERMINISTIC) == "deterministic"
        assert str(ToolRiskLevel.LOW_RISK_READ) == "low_risk_read"
        assert str(ToolRiskLevel.HIGH_RISK_MUTATION) == "high_risk_mutation"
        assert str(ToolRiskLevel.IRREVERSIBLE) == "irreversible"
        assert str(ToolRiskLevel.PENDING_APPROVAL) == "pending_approval"

    def test_invalid_risk_level_rejected(self) -> None:
        with pytest.raises(ValueError):
            ToolRiskLevel("unrestricted_root_access")


class TestToolContext:
    """Validate ToolContext immutability, validation, and tenant isolation."""

    def test_valid_tool_context_creation(self) -> None:
        ctx = ToolContext(
            run_id="run-123",
            tenant_id="tenant-alpha",
            request_id="req-999",
            idempotency_key="idem-abc",
            user_id="user-456",
            user_role="admin",
        )
        assert ctx.run_id == "run-123"
        assert ctx.tenant_id == "tenant-alpha"
        assert ctx.request_id == "req-999"
        assert ctx.idempotency_key == "idem-abc"
        assert ctx.user_id == "user-456"
        assert ctx.user_role == "admin"

    def test_tool_context_immutability(self) -> None:
        ctx = ToolContext(
            run_id="run-123",
            tenant_id="tenant-alpha",
            request_id="req-999",
            idempotency_key="idem-abc",
        )
        with pytest.raises(ValidationError):
            ctx.tenant_id = "tenant-attacker"  # type: ignore[misc]

    def test_empty_required_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            ToolContext(
                run_id="",
                tenant_id="tenant-alpha",
                request_id="req-1",
                idempotency_key="idem-1",
            )
        with pytest.raises(ValidationError):
            ToolContext(
                run_id="run-1",
                tenant_id="",
                request_id="req-1",
                idempotency_key="idem-1",
            )


class TestToolContractAndSchema:
    """Validate Tool contract, OpenRouter schema generation, and execution."""

    def test_schema_generation_conforms_to_openrouter_format(self) -> None:
        tool = DummySearchTool()
        schema = tool.to_openrouter_tool_definition()

        assert schema["type"] == "function"
        fn = schema["function"]
        assert fn["name"] == "search_knowledge"
        assert fn["description"] == "Search organizational documents and knowledge base."
        assert "parameters" in fn
        params = fn["parameters"]
        assert params["type"] == "object"
        assert "query" in params["properties"]
        assert "top_k" in params["properties"]
        assert params["properties"]["query"]["type"] == "string"
        assert "query" in params["required"]

    def test_validate_arguments_from_dict_and_json(self) -> None:
        tool = DummySearchTool()

        # Dict validation
        parsed1 = tool.validate_arguments({"query": "encryption policy", "top_k": 5})
        assert isinstance(parsed1, SampleSearchInput)
        assert parsed1.query == "encryption policy"
        assert parsed1.top_k == 5

        # JSON string validation
        raw_json = json.dumps({"query": "retention policy", "top_k": 2})
        parsed2 = tool.validate_arguments(raw_json)
        assert isinstance(parsed2, SampleSearchInput)
        assert parsed2.query == "retention policy"

    def test_invalid_arguments_raise_tool_validation_error(self) -> None:
        tool = DummySearchTool()

        # Missing required field
        with pytest.raises(ToolValidationError) as exc:
            tool.validate_arguments({"top_k": 5})
        assert "validation_errors" in exc.value.details
        assert "Field required" in str(exc.value.details)

        # Invalid type / out of bounds
        with pytest.raises(ToolValidationError):
            tool.validate_arguments({"query": "valid query", "top_k": 999})

    @pytest.mark.asyncio
    async def test_tool_run_safe_success(self) -> None:
        tool = DummySearchTool()
        ctx = ToolContext(
            run_id="run-1",
            tenant_id="tenant-42",
            request_id="req-1",
            idempotency_key="idem-1",
        )
        args = SampleSearchInput(query="encryption standards", top_k=1)

        result = await tool.run_safe(tool_call_id="call-001", arguments=args, context=ctx)

        assert isinstance(result, ToolExecutionResult)
        assert result.tool_call_id == "call-001"
        assert result.tool_name == "search_knowledge"
        assert result.status == "success"
        assert result.result_data is not None
        assert "tenant-42" in result.result_data["results"][0]
        assert result.error_message is None
        assert result.latency_ms >= 0

    @pytest.mark.asyncio
    async def test_tool_run_safe_internal_failure_isolation(self) -> None:
        tool = DummyFailingTool()
        ctx = ToolContext(
            run_id="run-1",
            tenant_id="tenant-42",
            request_id="req-1",
            idempotency_key="idem-1",
        )
        args = SampleSearchInput(query="test", top_k=1)

        result = await tool.run_safe(tool_call_id="call-002", arguments=args, context=ctx)

        assert result.status == "runtime_error"
        assert result.result_data is None
        assert "Simulated internal tool crash" in (result.error_message or "")


class TestAgentLimitsConfiguration:
    """Validate typed AgentLimits settings and boundaries."""

    def test_valid_default_limits(self) -> None:
        limits = AgentLimits()
        assert limits.max_iterations == 5
        assert limits.max_tool_calls == 10
        assert limits.max_execution_time_seconds == 30.0
        assert limits.max_tokens_total == 10_000
        assert limits.max_cost_usd == 0.50
        assert limits.max_tool_result_characters == 20_000
        assert limits.max_consecutive_tool_failures == 3

    def test_from_settings_factory(self) -> None:
        settings = Settings(
            agent_max_iterations=8,
            agent_max_tool_calls=12,
            agent_max_execution_time_seconds=45.0,
            agent_max_tokens_total=25_000,
            agent_max_cost_usd=1.50,
            agent_max_tool_result_characters=30_000,
            agent_max_consecutive_tool_failures=4,
        )
        limits = AgentLimits.from_settings(settings)
        assert limits.max_iterations == 8
        assert limits.max_tool_calls == 12
        assert limits.max_execution_time_seconds == 45.0
        assert limits.max_tokens_total == 25_000
        assert limits.max_cost_usd == 1.50
        assert limits.max_tool_result_characters == 30_000
        assert limits.max_consecutive_tool_failures == 4

    def test_invalid_negative_or_zero_limits_rejected(self) -> None:
        with pytest.raises(ValidationError):
            AgentLimits(max_iterations=0)
        with pytest.raises(ValidationError):
            AgentLimits(max_tool_calls=-1)
        with pytest.raises(ValidationError):
            AgentLimits(max_execution_time_seconds=-10.0)
        with pytest.raises(ValidationError):
            AgentLimits(max_cost_usd=-0.05)


class TestCostEstimateSemantics:
    """Validate that unknown cost is never misrepresented as free ($0.00)."""

    def test_known_cost_within_budget(self) -> None:
        cost = CostEstimate(is_known=True, cost_usd=0.25)
        assert cost.is_known is True
        assert cost.cost_usd == 0.25
        assert cost.is_within_budget(0.50) is True
        assert cost.is_within_budget(0.20) is False

    def test_free_model_pricing_is_known_zero(self) -> None:
        cost = CostEstimate(is_known=True, cost_usd=0.0)
        assert cost.is_known is True
        assert cost.cost_usd == 0.0
        assert cost.is_within_budget(0.10) is True

    def test_unknown_cost_is_never_fake_zero(self) -> None:
        cost = CostEstimate(is_known=False, cost_usd=None)
        assert cost.is_known is False
        assert cost.cost_usd is None
        # Must not masquerade as $0.00
        assert cost.cost_usd != 0.0

    def test_unknown_cost_budget_policy(self) -> None:
        cost = CostEstimate(is_known=False, cost_usd=None)
        # By default, unknown cost allows execution with a warning, but signals budget uncertainty
        assert cost.is_budget_exceeded(0.50) is False


class TestErrorContracts:
    """Validate error taxonomy and inheritance."""

    def test_error_hierarchy(self) -> None:
        from aegisai.agent.contracts import AgentRuntimeError
        from aegisai.errors import AegisAIError

        err = ToolNotFoundError("search_knowledge")
        assert isinstance(err, AgentRuntimeError)
        assert isinstance(err, AegisAIError)
        assert "search_knowledge" in str(err)
