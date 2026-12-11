from __future__ import annotations

import asyncio

from pydantic import BaseModel, Field

from minicode_py.models import ToolResult
from minicode_py.permissions import ActionKind, ActionRequest
from minicode_py.tools.base import BaseTool, ToolContext


class RunCommandArgs(BaseModel):
    command: str = Field(min_length=1, max_length=20_000)
    timeout_seconds: float = Field(default=120.0, ge=0.1, le=3600.0)


class RunCommandTool(BaseTool):
    name = "run_command"
    description = "Run a foreground shell command in the workspace after approval."
    args_model = RunCommandArgs
    mutating = True

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = RunCommandArgs.model_validate(arguments)
        approved = await context.authorize(
            ActionRequest(kind=ActionKind.SHELL, target=args.command, reason="Run shell command")
        )
        if not approved:
            return ToolResult.warning(
                "Command was not approved",
                code="permission_denied",
                content=args.command,
                next_actions=["Ask the user to approve the command"],
            )
        process = await asyncio.create_subprocess_shell(
            args.command,
            cwd=context.workspace.root,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), args.timeout_seconds)
        except TimeoutError:
            process.kill()
            await process.wait()
            return ToolResult.error(
                f"Command timed out after {args.timeout_seconds:g}s",
                code="timeout",
                next_actions=["Increase the timeout or run a narrower command"],
            )
        output = stdout.decode(errors="replace")
        error_output = stderr.decode(errors="replace")
        combined = output + (("\n" if output and error_output else "") + error_output)
        metadata = {"exit_code": process.returncode, "command": args.command}
        if process.returncode == 0:
            return ToolResult.success("Command completed", content=combined, metadata=metadata)
        return ToolResult.error(
            f"Command exited with code {process.returncode}",
            code="nonzero_exit",
            content=combined,
            next_actions=["Inspect the output, correct the issue, and retry"],
            metadata=metadata,
        )
