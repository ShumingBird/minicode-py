from __future__ import annotations

import json
import os
import re
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from pydantic import BaseModel, ConfigDict, Field, field_validator

from minicode_py.models import ToolDefinition, ToolResult
from minicode_py.permissions import ActionKind, ActionRequest
from minicode_py.tools.base import BaseTool, ToolContext

RemoteCaller = Callable[[str, dict[str, object]], Awaitable[tuple[str, bool]]]
_ENV_REFERENCE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")


class MCPServerConfig(BaseModel):
    name: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_-]+$")
    command: str = Field(min_length=1)
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    cwd: Path | None = None

    @field_validator("env")
    @classmethod
    def validate_env_references(cls, value: dict[str, str]) -> dict[str, str]:
        if any(_ENV_REFERENCE.fullmatch(reference) is None for reference in value.values()):
            raise ValueError("MCP env values must be an environment reference such as ${TOKEN}")
        return value

    def resolved_env(self) -> dict[str, str]:
        resolved: dict[str, str] = {}
        for key, reference in self.env.items():
            match = _ENV_REFERENCE.fullmatch(reference)
            if match is None:
                raise ValueError("Invalid environment reference")
            env_name = match.group(1)
            if env_name not in os.environ:
                raise ValueError(f"Required environment variable is missing: {env_name}")
            resolved[key] = os.environ[env_name]
        return resolved


class MCPConfigStore:
    def __init__(self, path: Path) -> None:
        self.path = path

    def add(self, config: MCPServerConfig) -> None:
        configs = {item.name: item for item in self.list_servers()}
        configs[config.name] = config
        self._write(list(configs.values()))

    def remove(self, name: str) -> None:
        configs = [config for config in self.list_servers() if config.name != name]
        self._write(configs)

    def list_servers(self) -> list[MCPServerConfig]:
        if not self.path.is_file():
            return []
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return [MCPServerConfig.model_validate(item) for item in payload]

    def _write(self, configs: list[MCPServerConfig]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        temporary.write_text(
            json.dumps([config.model_dump(mode="json") for config in configs], indent=2),
            encoding="utf-8",
        )
        temporary.replace(self.path)


class DynamicArguments(BaseModel):
    model_config = ConfigDict(extra="allow")


class MCPRemoteTool(BaseTool):
    args_model = DynamicArguments
    mutating = True

    def __init__(
        self,
        *,
        server_name: str,
        name: str,
        description: str,
        input_schema: dict[str, Any],
        caller: RemoteCaller,
    ) -> None:
        self.server_name = server_name
        self.name = name
        self.description = description
        self.input_schema = input_schema
        self.caller = caller

    def definition(self) -> ToolDefinition:
        return ToolDefinition(
            name=self.name,
            description=f"[MCP:{self.server_name}] {self.description}",
            input_schema=self.input_schema,
        )

    async def invoke(self, arguments: dict[str, object], context: ToolContext) -> ToolResult:
        errors = sorted(Draft202012Validator(self.input_schema).iter_errors(arguments), key=str)
        if errors:
            return ToolResult.error(
                f"Invalid arguments for {self.name}",
                code="validation_error",
                content="\n".join(error.message for error in errors),
                next_actions=["Correct the MCP tool arguments and retry"],
            )
        approved = await context.authorize(
            ActionRequest(
                kind=ActionKind.NETWORK,
                target=f"mcp:{self.server_name}:{self.name}",
                reason="Call an external MCP tool",
            )
        )
        if not approved:
            return ToolResult.warning(
                "MCP tool call was not approved",
                code="permission_denied",
                next_actions=["Ask the user to approve the MCP tool call"],
            )
        content, is_error = await self.caller(self.name, arguments)
        if is_error:
            return ToolResult.error(
                f"MCP tool {self.name} returned an error",
                code="mcp_error",
                content=content,
                next_actions=["Inspect the MCP server output before retrying"],
            )
        return ToolResult.success(f"MCP tool {self.name} completed", content=content)

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        return await self.invoke(arguments.model_dump(exclude_none=True), context)


@asynccontextmanager
async def connect_mcp_server(config: MCPServerConfig) -> AsyncIterator[list[MCPRemoteTool]]:
    parameters = StdioServerParameters(
        command=config.command,
        args=config.args,
        env=config.resolved_env() or None,
        cwd=config.cwd,
    )
    async with (
        stdio_client(parameters) as (read_stream, write_stream),
        ClientSession(read_stream, write_stream) as session,
    ):
        await session.initialize()
        discovered = await session.list_tools()

        async def call_tool(name: str, arguments: dict[str, object]) -> tuple[str, bool]:
            result = await session.call_tool(name, arguments)
            blocks: list[str] = []
            for block in getattr(result, "content", []):
                text = getattr(block, "text", None)
                blocks.append(text if text is not None else block.model_dump_json())
            return ("\n".join(blocks), bool(getattr(result, "is_error", False)))

        yield [
            MCPRemoteTool(
                server_name=config.name,
                name=tool.name,
                description=tool.description or "External MCP tool",
                input_schema=tool.input_schema,
                caller=call_tool,
            )
            for tool in discovered.tools
        ]
