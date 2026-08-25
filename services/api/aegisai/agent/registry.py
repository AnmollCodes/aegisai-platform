"""
AegisAI — Tool Registry

Manages tool registration, lookup, and pre-filtered schema discovery for the Agent Runtime.

Invariants:
- Registration is explicit and deterministic.
- Duplicate tool names are strictly rejected.
- Registry does NOT use global mutable state; it is instantiated and owned by the application.
- Supports pre-filtering tool schemas via ToolAuthorizer before exposing them to the LLM.
"""

from __future__ import annotations

import re
from typing import Any

from aegisai.agent.authorization import ToolAuthorizer
from aegisai.agent.contracts import DuplicateToolError, ToolNotFoundError
from aegisai.agent.tool import Tool

TOOL_NAME_PATTERN = re.compile(r"^[a-zA-Z0-9_]{1,64}$")


class ToolRegistry:
    """Central repository of tools available to the Agent Runtime."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a new tool instance in the registry."""
        if not tool.name or not TOOL_NAME_PATTERN.match(tool.name):
            raise ValueError(
                f"Invalid tool name '{tool.name}'. Must match pattern {TOOL_NAME_PATTERN.pattern}"
            )

        if tool.name in self._tools:
            raise DuplicateToolError(tool.name)

        self._tools[tool.name] = tool

    def get(self, name: str) -> Tool | None:
        """Retrieve a tool by name, or return None if not found."""
        return self._tools.get(name)

    def get_or_raise(self, name: str) -> Tool:
        """Retrieve a tool by name, or raise ToolNotFoundError."""
        tool = self.get(name)
        if tool is None:
            raise ToolNotFoundError(name)
        return tool

    def has(self, name: str) -> bool:
        """Return True if a tool with the given name is registered."""
        return name in self._tools

    def all(self) -> list[Tool]:
        """Return all registered tools sorted deterministically by name."""
        return sorted(self._tools.values(), key=lambda t: t.name)

    def get_definitions_for_context(
        self,
        tenant_id: str,
        user_role: str,
        authorizer: ToolAuthorizer,
    ) -> list[dict[str, Any]]:
        """Return pre-filtered tool definitions authorized for the given tenant/user.

        Prevents unauthorized or high-risk tools from ever reaching the LLM prompt.
        """
        authorized_tools = [
            tool
            for tool in self.all()
            if authorizer.is_tool_permitted(tenant_id=tenant_id, user_role=user_role, tool=tool)
        ]
        return [tool.to_openrouter_tool_definition() for tool in authorized_tools]
