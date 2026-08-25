"""
AegisAI — Tool Authorization Policy Boundary

Defines:
- ToolAuthorizer: Abstract protocol for tool permission enforcement.
- DefaultToolAuthorizer: Policy permitting READ_ONLY and DETERMINISTIC tools,
  while rejecting HIGH_RISK_MUTATION, IRREVERSIBLE, and unapproved tools.
  Supports tenant-specific allowlists and denylists.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel

from aegisai.agent.contracts import ToolContext, ToolRiskLevel
from aegisai.agent.tool import Tool


class ToolAuthorizer(ABC):
    """Protocol for governing tool visibility and execution permissions."""

    @abstractmethod
    def is_tool_permitted(self, tenant_id: str, user_role: str, tool: Tool) -> bool:
        """Evaluate whether a tool definition should be presented to the model."""
        pass

    @abstractmethod
    def authorize_execution(self, context: ToolContext, tool: Tool, arguments: BaseModel) -> bool:
        """Evaluate execution-time authorization for a tool call."""
        pass


class DefaultToolAuthorizer(ToolAuthorizer):
    """Default enterprise policy implementation.

    - READ_ONLY and DETERMINISTIC tools are permitted for all active tenants.
    - HIGH_RISK_MUTATION and IRREVERSIBLE tools are blocked by default in Phase 4.1.
    - Supports per-tenant allowlists and denylists.
    """

    def __init__(
        self,
        tenant_allowlists: dict[str, set[str]] | None = None,
        tenant_denylists: dict[str, set[str]] | None = None,
    ) -> None:
        self._tenant_allowlists = tenant_allowlists or {}
        self._tenant_denylists = tenant_denylists or {}

    def is_tool_permitted(self, tenant_id: str, user_role: str, tool: Tool) -> bool:
        """Check whether tool should be advertised to the LLM for this tenant/user."""
        # 1. Check Tenant Denylist
        if tenant_id in self._tenant_denylists and tool.name in self._tenant_denylists[tenant_id]:
            return False

        # 2. Check Tenant Allowlist (if configured, must be in allowlist)
        if (
            tenant_id in self._tenant_allowlists
            and tool.name not in self._tenant_allowlists[tenant_id]
        ):
            return False

        # 3. Check Risk Classification Policy
        return tool.risk_level in (
            ToolRiskLevel.READ_ONLY,
            ToolRiskLevel.DETERMINISTIC,
            ToolRiskLevel.LOW_RISK_READ,
        )

    def authorize_execution(self, context: ToolContext, tool: Tool, arguments: BaseModel) -> bool:
        """Enforce execution-time authorization check."""
        return self.is_tool_permitted(context.tenant_id, context.user_role, tool)
