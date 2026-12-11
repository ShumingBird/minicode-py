from __future__ import annotations

import asyncio

from pydantic import BaseModel, Field

from minicode_py.background import BackgroundTask, BackgroundTaskManager, BackgroundTaskStatus
from minicode_py.models import ToolResult
from minicode_py.permissions import ActionKind, ActionRequest
from minicode_py.subagents import (
    SubagentCancelledError,
    SubagentLimitError,
    SubagentManager,
    SubagentStatus,
)
from minicode_py.tools.base import BaseTool, ToolContext

_DEFAULT_WAIT_TIMEOUT_SECONDS = 30.0
_POLL_INTERVAL_SECONDS = 0.05


class StartBackgroundTaskArgs(BaseModel):
    command: str = Field(min_length=1, max_length=20_000)
    cwd: str = Field(default=".", min_length=1, max_length=2_000)


class StartBackgroundTaskTool(BaseTool):
    name = "start_background_task"
    description = "Start an approved shell command as a tracked background task."
    args_model = StartBackgroundTaskArgs
    mutating = True

    def __init__(self, manager: BackgroundTaskManager) -> None:
        self.manager = manager

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = StartBackgroundTaskArgs.model_validate(arguments)
        cwd = context.workspace.resolve(args.cwd)
        if not cwd.is_dir():
            return ToolResult.error(
                f"Working directory does not exist: {args.cwd}",
                code="not_found",
                next_actions=["Choose a directory inside the workspace"],
            )
        approved = await context.authorize(
            ActionRequest(
                kind=ActionKind.SHELL,
                target=args.command,
                reason=f"Start background command in {args.cwd}",
            )
        )
        if not approved:
            return ToolResult.warning(
                "Background command was not approved",
                code="permission_denied",
                content=args.command,
                next_actions=["Ask the user to approve the background command"],
            )
        task_id = await self.manager.start(args.command, cwd=cwd)
        return ToolResult.success(
            "Started background task",
            metadata={"task_id": task_id, "status": BackgroundTaskStatus.RUNNING.value},
            next_actions=["Poll get_background_task or wait for completion"],
        )


class BackgroundTaskIdArgs(BaseModel):
    task_id: str = Field(min_length=1)


class GetBackgroundTaskArgs(BackgroundTaskIdArgs):
    wait: bool = False
    timeout_seconds: float = Field(default=_DEFAULT_WAIT_TIMEOUT_SECONDS, ge=0.0, le=3600.0)


def _background_result(task: BackgroundTask) -> ToolResult:
    metadata = {
        "task_id": task.id,
        "status": task.status.value,
        "exit_code": task.exit_code,
        "command": task.command,
        "cwd": str(task.cwd),
    }
    if task.status is BackgroundTaskStatus.FAILED:
        return ToolResult.error(
            f"Background task exited with code {task.exit_code}",
            code="background_failed",
            content=task.output,
            metadata=metadata,
            next_actions=["Inspect the output before starting a replacement task"],
        )
    return ToolResult.success(
        f"Background task is {task.status.value}",
        content=task.output,
        metadata=metadata,
    )


class GetBackgroundTaskTool(BaseTool):
    name = "get_background_task"
    description = "Inspect a background task, optionally waiting for it to finish."
    args_model = GetBackgroundTaskArgs
    # Read-only: it reports tracked state. ``wait=True`` only polls until the
    # manager observes a terminal status; it never starts, stops, or rewrites the
    # task, so it is safe under plan mode and for read-only subagents.
    mutating = False

    def __init__(self, manager: BackgroundTaskManager) -> None:
        self.manager = manager

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = GetBackgroundTaskArgs.model_validate(arguments)
        if args.wait:
            return await self._wait_for_task(args)
        try:
            task = self.manager.get(args.task_id)
        except KeyError:
            return ToolResult.error(
                f"Unknown background task: {args.task_id}",
                code="unknown_background_task",
                retryable=False,
            )
        return _background_result(task)

    async def _wait_for_task(self, args: GetBackgroundTaskArgs) -> ToolResult:
        """Poll the manager so a hung command cannot pin the agent loop forever."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + args.timeout_seconds
        while True:
            try:
                task = self.manager.get(args.task_id)
            except KeyError:
                return ToolResult.error(
                    f"Unknown background task: {args.task_id}",
                    code="unknown_background_task",
                    retryable=False,
                )
            if task.status is not BackgroundTaskStatus.RUNNING:
                return _background_result(task)
            if loop.time() >= deadline:
                return ToolResult.error(
                    f"Background task still running after {args.timeout_seconds:g}s",
                    code="timeout",
                    content=task.output,
                    next_actions=["Poll again with a larger timeout_seconds or stop the task"],
                    retryable=True,
                    metadata={
                        "task_id": task.id,
                        "status": task.status.value,
                        "command": task.command,
                        "timeout_seconds": args.timeout_seconds,
                    },
                )
            await asyncio.sleep(min(_POLL_INTERVAL_SECONDS, max(0.0, deadline - loop.time())))


class ListBackgroundTasksArgs(BaseModel):
    pass


class ListBackgroundTasksTool(BaseTool):
    name = "list_background_tasks"
    description = "List tracked background tasks and their current status."
    args_model = ListBackgroundTasksArgs
    # Read-only: returns copies of the tracked records.
    mutating = False

    def __init__(self, manager: BackgroundTaskManager) -> None:
        self.manager = manager

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        tasks = self.manager.list_tasks()
        content = "\n".join(f"{task.id}\t{task.status.value}\t{task.command}" for task in tasks)
        return ToolResult.success(
            f"Found {len(tasks)} background tasks",
            content=content,
            metadata={"task_ids": [task.id for task in tasks]},
        )


class StopBackgroundTaskTool(BaseTool):
    name = "stop_background_task"
    description = "Stop a tracked background task."
    args_model = BackgroundTaskIdArgs
    mutating = True

    def __init__(self, manager: BackgroundTaskManager) -> None:
        self.manager = manager

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = BackgroundTaskIdArgs.model_validate(arguments)
        try:
            await self.manager.stop(args.task_id)
            task = self.manager.get(args.task_id)
        except KeyError:
            return ToolResult.error(
                f"Unknown background task: {args.task_id}",
                code="unknown_background_task",
                retryable=False,
            )
        return _background_result(task)


class SpawnSubagentArgs(BaseModel):
    task: str = Field(min_length=1, max_length=20_000)


class SpawnSubagentTool(BaseTool):
    name = "spawn_subagent"
    description = "Spawn one of at most three concurrent read-only research subagents."
    args_model = SpawnSubagentArgs
    mutating = True

    def __init__(self, manager: SubagentManager) -> None:
        self.manager = manager

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = SpawnSubagentArgs.model_validate(arguments)
        try:
            agent_id = self.manager.spawn(args.task)
        except SubagentLimitError as exc:
            return ToolResult.warning(
                str(exc),
                code="subagent_limit",
                next_actions=["Wait for or cancel an existing subagent before retrying"],
            )
        return ToolResult.success(
            "Spawned read-only subagent",
            metadata={"agent_id": agent_id, "status": SubagentStatus.RUNNING.value},
            next_actions=["Use wait_subagent to collect the report"],
        )


class SubagentIdArgs(BaseModel):
    agent_id: str = Field(min_length=1)


class WaitSubagentArgs(SubagentIdArgs):
    timeout_seconds: float = Field(default=_DEFAULT_WAIT_TIMEOUT_SECONDS, ge=0.0, le=3600.0)


class WaitSubagentTool(BaseTool):
    name = "wait_subagent"
    description = "Wait for a read-only subagent and return its report."
    args_model = WaitSubagentArgs
    mutating = True

    def __init__(self, manager: SubagentManager) -> None:
        self.manager = manager

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = WaitSubagentArgs.model_validate(arguments)
        try:
            report = await self.manager.wait(args.agent_id, wait_seconds=args.timeout_seconds)
        except KeyError:
            return ToolResult.error(
                f"Unknown subagent: {args.agent_id}",
                code="unknown_subagent",
                retryable=False,
            )
        except TimeoutError:
            return ToolResult.error(
                f"Subagent still running after {args.timeout_seconds:g}s",
                code="timeout",
                next_actions=["Poll wait_subagent again or cancel the subagent"],
                retryable=True,
                metadata={
                    "agent_id": args.agent_id,
                    "status": SubagentStatus.RUNNING.value,
                    "timeout_seconds": args.timeout_seconds,
                },
            )
        except SubagentCancelledError:
            return ToolResult.error(
                f"Subagent was cancelled: {args.agent_id}",
                code="cancelled",
                next_actions=["Spawn a new subagent if the report is still required"],
                retryable=False,
                metadata={
                    "agent_id": args.agent_id,
                    "status": SubagentStatus.CANCELLED.value,
                    "exception_type": "CancelledError",
                },
            )
        except Exception as exc:
            return ToolResult.error(
                f"Subagent failed: {exc}",
                code="subagent_failed",
                retryable=False,
            )
        return ToolResult.success(
            "Subagent completed",
            content=report,
            metadata={"agent_id": args.agent_id, "status": SubagentStatus.COMPLETED.value},
        )


class SubagentStatusTool(BaseTool):
    name = "subagent_status"
    description = "Get the current status of a read-only subagent."
    args_model = SubagentIdArgs
    # Read-only: looks up the recorded status without touching the task.
    mutating = False

    def __init__(self, manager: SubagentManager) -> None:
        self.manager = manager

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = SubagentIdArgs.model_validate(arguments)
        try:
            status = self.manager.status(args.agent_id)
        except KeyError:
            return ToolResult.error(
                f"Unknown subagent: {args.agent_id}",
                code="unknown_subagent",
                retryable=False,
            )
        return ToolResult.success(
            f"Subagent is {status.value}",
            metadata={"agent_id": args.agent_id, "status": status.value},
        )


class CancelSubagentTool(BaseTool):
    name = "cancel_subagent"
    description = "Cancel a running read-only subagent."
    args_model = SubagentIdArgs
    mutating = True

    def __init__(self, manager: SubagentManager) -> None:
        self.manager = manager

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = SubagentIdArgs.model_validate(arguments)
        try:
            self.manager.close(args.agent_id)
        except KeyError:
            return ToolResult.error(
                f"Unknown subagent: {args.agent_id}",
                code="unknown_subagent",
                retryable=False,
            )
        return ToolResult.success(
            "Cancelled subagent",
            metadata={"agent_id": args.agent_id, "status": SubagentStatus.CANCELLED.value},
        )
