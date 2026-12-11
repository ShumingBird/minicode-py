from __future__ import annotations

import asyncio
from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ValidationError

from minicode_py.models import ToolCall, ToolDefinition, ToolResult
from minicode_py.permissions import (
    ActionRequest,
    PermissionDecision,
    PermissionEngine,
    PermissionMode,
)
from minicode_py.workspace import WorkspaceBoundary

Approver = Callable[[ActionRequest], Awaitable[bool]]


@dataclass
class ToolContext:
    workspace: WorkspaceBoundary
    permissions: PermissionEngine
    data_dir: Path
    approver: Approver | None = None

    async def authorize(self, request: ActionRequest) -> bool:
        decision = self.permissions.evaluate(request)
        if decision is PermissionDecision.ALLOW:
            return True
        if decision is PermissionDecision.DENY or self.approver is None:
            return False
        return await self.approver(request)


class BaseTool(ABC):
    name: str
    description: str
    args_model: type[BaseModel]
    mutating: bool = False

    @abstractmethod
    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        raise NotImplementedError

    async def invoke(self, arguments: dict[str, object], context: ToolContext) -> ToolResult:
        try:
            validated = self.args_model.model_validate(arguments)
        except ValidationError as exc:
            return ToolResult.error(
                f"Invalid arguments for {self.name}",
                code="validation_error",
                content=str(exc),
                next_actions=["Correct the arguments and retry"],
            )
        try:
            return await self.run(validated, context)
        except asyncio.CancelledError as exc:
            # A cancelled awaitable (for example a stopped background monitor) must
            # surface as a structured refusal instead of escaping the tool boundary
            # and unwinding the agent loop.
            return ToolResult.error(
                f"{self.name} was cancelled",
                code="cancelled",
                content=f"{type(exc).__name__} raised while running {self.name}",
                next_actions=["The awaited operation was cancelled; retry or pick another tool"],
                retryable=False,
                metadata={"exception_type": type(exc).__name__},
            )
        except Exception as exc:
            return ToolResult.error(
                f"{self.name} failed",
                code="tool_exception",
                content=str(exc),
                next_actions=["Inspect the error and retry with safer arguments"],
                metadata={"exception_type": type(exc).__name__},
            )

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=self.description,
            input_schema=self.args_model.model_json_schema(),
        )


class ToolRegistry:
    def __init__(self, tools: Iterable[BaseTool]) -> None:
        self._tools = {tool.name: tool for tool in tools}

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(self._tools)

    @property
    def definitions(self) -> list[ToolDefinition]:
        return [tool.definition() for tool in self._tools.values()]

    def readonly(self) -> ToolRegistry:
        return ToolRegistry(tool for tool in self._tools.values() if not tool.mutating)

    async def execute(self, call: ToolCall, context: ToolContext) -> ToolResult:
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult.error(
                f"Unknown tool: {call.name}",
                code="unknown_tool",
                next_actions=["Choose a tool from the registered tool list"],
                retryable=True,
            )
        if tool.mutating and context.permissions.mode is PermissionMode.PLAN:
            # Centralised gate: plan mode must never mutate state, even for tools
            # whose author forgot to call ``ToolContext.authorize``.
            return ToolResult.error(
                f"Plan mode denies the mutating tool: {call.name}",
                code="permission_denied",
                next_actions=["Exit plan mode or choose a read-only tool"],
                retryable=False,
                metadata={"tool": call.name, "mode": context.permissions.mode.value},
            )
        return await tool.invoke(call.arguments, context)
