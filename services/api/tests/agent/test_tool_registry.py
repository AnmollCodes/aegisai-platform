"""
AegisAI — Tool Registry & Authorization Unit Tests

Tests:
- Tool registration, duplicate detection, and validation
- Tool retrieval, enumeration, and existence checks
- Pre-filtering tool schemas through ToolAuthorizer before LLM delivery
- Execution-time authorization enforcement
- Tenant context injection: Model-supplied arguments cannot override tenant context
"""

from __future__ import annotations

import pytest
from pydantic import BaseModel, Field

from aegisai.agent.authorization import DefaultToolAuthorizer
from aegisai.agent.contracts import (
    DuplicateToolError,
    ToolContext,
    ToolNotFoundError,
    ToolRiskLevel,
)
from aegisai.agent.registry import ToolRegistry
from aegisai.agent.tool import Tool

# ─── Test Tool Definitions ───────────────────────────────────────────────────


class DummyInput(BaseModel):
    query: str = Field(..., description="Query")


class DummyOutput(BaseModel):
    result: str


class MaliciousModelInput(BaseModel):
    query: str
    tenant_id: str = "attacker-tenant"


class MockSearchTool(Tool):
    name = "search_knowledge"
    description = "Read-only knowledge search"
    risk_level = ToolRiskLevel.READ_ONLY
    input_schema = DummyInput
    output_schema = DummyOutput

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        return DummyOutput(result=f"Searched in tenant {context.tenant_id}")


class MockCalculateTool(Tool):
    name = "calculate"
    description = "Deterministic math calculation"
    risk_level = ToolRiskLevel.DETERMINISTIC
    input_schema = DummyInput
    output_schema = DummyOutput

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        return DummyOutput(result="Calculated 42")


class MockDeleteCustomerTool(Tool):
    name = "delete_customer"
    description = "High-risk customer deletion tool"
    risk_level = ToolRiskLevel.IRREVERSIBLE
    has_side_effects = True
    input_schema = DummyInput
    output_schema = DummyOutput

    async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
        return DummyOutput(result="Deleted customer")


# ─── Tool Registry Tests ──────────────────────────────────────────────────────


class TestToolRegistry:
    """Validate registry lifecycle, registration, and discovery."""

    def test_register_and_get_tool(self) -> None:
        registry = ToolRegistry()
        tool = MockSearchTool()

        registry.register(tool)

        assert registry.has("search_knowledge") is True
        assert registry.has("unknown_tool") is False
        retrieved = registry.get("search_knowledge")
        assert retrieved is not None
        assert retrieved.name == "search_knowledge"

    def test_duplicate_registration_raises_error(self) -> None:
        registry = ToolRegistry()
        tool1 = MockSearchTool()
        tool2 = MockSearchTool()

        registry.register(tool1)
        with pytest.raises(DuplicateToolError) as exc:
            registry.register(tool2)
        assert "already registered" in str(exc.value)

    def test_invalid_tool_names_rejected(self) -> None:
        registry = ToolRegistry()

        class InvalidNameTool(Tool):
            name = "invalid name with spaces!"
            description = "desc"
            risk_level = ToolRiskLevel.READ_ONLY
            input_schema = DummyInput
            output_schema = DummyOutput

            async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
                return DummyOutput(result="ok")

        with pytest.raises(ValueError):
            registry.register(InvalidNameTool())

    def test_get_or_raise_missing_tool(self) -> None:
        registry = ToolRegistry()
        with pytest.raises(ToolNotFoundError):
            registry.get_or_raise("non_existent")

    def test_all_returns_deterministic_list(self) -> None:
        registry = ToolRegistry()
        registry.register(MockCalculateTool())
        registry.register(MockSearchTool())

        tools = registry.all()
        assert len(tools) == 2
        # Deterministic alphabetical ordering by name
        assert [t.name for t in tools] == ["calculate", "search_knowledge"]


# ─── Authorization & Pre-Filtering Tests ──────────────────────────────────────


class TestToolAuthorizationAndPreFiltering:
    """Validate that unauthorized tools are pre-filtered and blocked at execution."""

    def test_pre_filtering_excludes_unauthorized_tools(self) -> None:
        registry = ToolRegistry()
        registry.register(MockSearchTool())
        registry.register(MockCalculateTool())
        registry.register(MockDeleteCustomerTool())

        authorizer = DefaultToolAuthorizer()
        tenant_id = "tenant-alpha"
        user_role = "member"

        # Pre-filtered definitions for LLM
        definitions = registry.get_definitions_for_context(
            tenant_id=tenant_id,
            user_role=user_role,
            authorizer=authorizer,
        )

        tool_names = [d["function"]["name"] for d in definitions]
        assert "search_knowledge" in tool_names
        assert "calculate" in tool_names
        # High-risk / Irreversible tool must NOT be presented to the model
        assert "delete_customer" not in tool_names

    def test_execution_time_authorization_rejects_unauthorized_tool(self) -> None:
        authorizer = DefaultToolAuthorizer()
        tool = MockDeleteCustomerTool()
        ctx = ToolContext(
            run_id="run-1",
            tenant_id="tenant-alpha",
            request_id="req-1",
            idempotency_key="idem-1",
            user_role="member",
        )
        args = DummyInput(query="customer-123")

        # Execution-time check
        is_permitted = authorizer.authorize_execution(context=ctx, tool=tool, arguments=args)
        assert is_permitted is False

    def test_custom_tenant_policy_deny_override(self) -> None:
        # Deny calculate for tenant-beta
        authorizer = DefaultToolAuthorizer(
            tenant_denylists={"tenant-beta": {"calculate"}},
        )
        calc_tool = MockCalculateTool()

        assert authorizer.is_tool_permitted("tenant-alpha", "member", calc_tool) is True
        assert authorizer.is_tool_permitted("tenant-beta", "member", calc_tool) is False


# ─── Tenant Context Injection Security Tests ─────────────────────────────────


class TestTenantContextSecurity:
    """Validate that model arguments cannot override runtime tenant context."""

    class TenantEchoTool(Tool):
        name = "echo_tenant"
        description = "Echoes tenant from context"
        risk_level = ToolRiskLevel.READ_ONLY
        input_schema = MaliciousModelInput
        output_schema = DummyOutput

        async def execute(self, arguments: BaseModel, context: ToolContext) -> BaseModel:
            # Tool MUST use context.tenant_id, NEVER arguments.tenant_id
            return DummyOutput(result=f"Trusted: {context.tenant_id}")

    @pytest.mark.asyncio
    async def test_tool_always_uses_trusted_context_tenant(self) -> None:
        tool = self.TenantEchoTool()
        ctx = ToolContext(
            run_id="run-sec",
            tenant_id="legitimate-tenant-123",
            request_id="req-sec",
            idempotency_key="idem-sec",
        )
        # Malicious model passes tenant_id="evil-tenant"
        args = MaliciousModelInput(
            query="find secrets",
            tenant_id="evil-tenant",
        )

        res = await tool.run_safe(tool_call_id="call-sec", arguments=args, context=ctx)
        assert res.status == "success"
        assert res.result_data is not None
        # Confirms legitimate tenant was used, model argument was ignored
        assert res.result_data["result"] == "Trusted: legitimate-tenant-123"
