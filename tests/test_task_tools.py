import asyncio
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from minicode_py.background import BackgroundTaskManager
from minicode_py.memory import MemoryKind, MemoryStore
from minicode_py.models import ToolCall, ToolStatus
from minicode_py.permissions import PermissionEngine, PermissionMode
from minicode_py.subagents import SubagentCancelledError, SubagentManager
from minicode_py.tools.base import BaseTool, ToolContext, ToolRegistry
from minicode_py.tools.extensions import ProposeMemoryTool
from minicode_py.tools.files import ReadFileTool, WriteFileTool
from minicode_py.tools.tasks import (
    CancelSubagentTool,
    GetBackgroundTaskTool,
    ListBackgroundTasksTool,
    SpawnSubagentTool,
    StartBackgroundTaskTool,
    StopBackgroundTaskTool,
    SubagentStatusTool,
    WaitSubagentTool,
)
from minicode_py.workspace import WorkspaceBoundary


def _shell_command(*argv: str) -> str:
    """Build a shell command line that survives both cmd.exe and /bin/sh.

    ``BackgroundTaskManager`` runs commands through ``create_subprocess_shell``, so the
    string is interpreted by cmd.exe on Windows and by /bin/sh elsewhere.  Windows
    quoting (``list2cmdline``) emits bare parentheses that POSIX sh rejects with
    ``Syntax error: "(" unexpected``, and POSIX quoting emits single quotes that
    cmd.exe does not honour.  Each platform therefore gets its own rule.
    """
    if sys.platform == "win32":
        return subprocess.list2cmdline(argv)
    return shlex.join(argv)


def make_context(
    tmp_path: Path, *, approve: bool = True, mode: PermissionMode = PermissionMode.DEFAULT
) -> ToolContext:
    async def approver(_request: object) -> bool:
        return approve

    workspace = WorkspaceBoundary(tmp_path)
    return ToolContext(
        workspace=workspace,
        permissions=PermissionEngine(workspace, mode=mode),
        data_dir=tmp_path / ".data",
        approver=approver,
    )


@pytest.mark.asyncio
async def test_background_tools_require_approval_and_capture_output(tmp_path: Path) -> None:
    manager = BackgroundTaskManager()
    start = StartBackgroundTaskTool(manager)
    get = GetBackgroundTaskTool(manager)
    command = _shell_command(sys.executable, "-c", "print('background-tool-ok')")

    denied = await start.invoke({"command": command}, make_context(tmp_path, approve=False))
    assert denied.status is ToolStatus.WARNING
    assert denied.metadata["code"] == "permission_denied"
    assert manager.list_tasks() == []

    started = await start.invoke({"command": command}, make_context(tmp_path))
    task_id = str(started.metadata["task_id"])
    completed = await get.invoke({"task_id": task_id, "wait": True}, make_context(tmp_path))

    assert started.status is ToolStatus.SUCCESS
    assert completed.status is ToolStatus.SUCCESS
    assert "background-tool-ok" in completed.content
    assert completed.metadata["status"] == "completed"
    assert completed.metadata["exit_code"] == 0


@pytest.mark.asyncio
async def test_background_stop_tool_cancels_running_process(tmp_path: Path) -> None:
    manager = BackgroundTaskManager()
    context = make_context(tmp_path)
    command = _shell_command(sys.executable, "-c", "import time; time.sleep(10)")
    started = await StartBackgroundTaskTool(manager).invoke({"command": command}, context)

    stopped = await StopBackgroundTaskTool(manager).invoke(
        {"task_id": started.metadata["task_id"]}, context
    )

    assert stopped.status is ToolStatus.SUCCESS
    assert stopped.metadata["status"] == "cancelled"


@pytest.mark.asyncio
async def test_background_wait_times_out_without_killing_the_task(tmp_path: Path) -> None:
    manager = BackgroundTaskManager()
    context = make_context(tmp_path)
    # Short-lived process: the wait must time out while it is still running, and
    # the task itself must be left alone so it can finish on its own.
    command = _shell_command(sys.executable, "-c", "import time; time.sleep(1.0)")
    started = await StartBackgroundTaskTool(manager).invoke({"command": command}, context)
    task_id = str(started.metadata["task_id"])

    timed_out = await GetBackgroundTaskTool(manager).invoke(
        {"task_id": task_id, "wait": True, "timeout_seconds": 0.1}, context
    )

    assert timed_out.status is ToolStatus.ERROR
    assert timed_out.metadata["code"] == "timeout"
    assert timed_out.retryable is True
    assert manager.get(task_id).status.value == "running"

    finished = await manager.wait(task_id)
    assert finished.status.value == "completed"


@pytest.mark.asyncio
async def test_subagent_tools_run_with_read_only_registry(tmp_path: Path) -> None:
    seen_tools: list[set[str]] = []

    async def worker(task: str, tools: ToolRegistry) -> str:
        seen_tools.append(set(tools.names))
        return f"report:{task}"

    manager = SubagentManager(
        registry=ToolRegistry([ReadFileTool(), WriteFileTool()]),
        worker=worker,
    )
    context = make_context(tmp_path)
    spawned = await SpawnSubagentTool(manager).invoke({"task": "inspect"}, context)
    agent_id = str(spawned.metadata["agent_id"])
    completed = await WaitSubagentTool(manager).invoke({"agent_id": agent_id}, context)
    status = await SubagentStatusTool(manager).invoke({"agent_id": agent_id}, context)

    assert completed.content == "report:inspect"
    assert completed.metadata["status"] == "completed"
    assert status.metadata["status"] == "completed"
    assert seen_tools == [{"read_file"}]


@pytest.mark.asyncio
async def test_subagent_tools_enforce_limit_and_support_cancel(tmp_path: Path) -> None:
    gate = asyncio.Event()

    async def worker(_task: str, _tools: ToolRegistry) -> str:
        await gate.wait()
        return "done"

    manager = SubagentManager(registry=ToolRegistry([]), worker=worker, max_concurrency=3)
    context = make_context(tmp_path)
    spawn = SpawnSubagentTool(manager)
    spawned = [await spawn.invoke({"task": str(index)}, context) for index in range(3)]

    rejected = await spawn.invoke({"task": "fourth"}, context)
    cancelled = await CancelSubagentTool(manager).invoke(
        {"agent_id": spawned[0].metadata["agent_id"]}, context
    )
    gate.set()
    await asyncio.gather(*(manager.wait(str(item.metadata["agent_id"])) for item in spawned[1:]))

    assert rejected.status is ToolStatus.WARNING
    assert rejected.metadata["code"] == "subagent_limit"
    assert cancelled.metadata["status"] == "cancelled"


@pytest.mark.asyncio
async def test_wait_subagent_reports_cancellation_instead_of_escaping(tmp_path: Path) -> None:
    gate = asyncio.Event()

    async def worker(_task: str, _tools: ToolRegistry) -> str:
        await gate.wait()
        return "done"

    manager = SubagentManager(registry=ToolRegistry([]), worker=worker)
    context = make_context(tmp_path)
    spawned = await SpawnSubagentTool(manager).invoke({"task": "research"}, context)
    agent_id = str(spawned.metadata["agent_id"])
    await CancelSubagentTool(manager).invoke({"agent_id": agent_id}, context)

    # Must be a structured result, never an escaped CancelledError.
    result = await WaitSubagentTool(manager).invoke({"agent_id": agent_id}, context)

    assert result.status is ToolStatus.ERROR
    assert result.metadata["code"] == "cancelled"
    assert result.metadata["exception_type"] == "CancelledError"
    assert result.retryable is False
    assert manager.status(agent_id).value == "cancelled"


@pytest.mark.asyncio
async def test_subagent_wait_times_out_without_killing_the_worker() -> None:
    never = asyncio.Event()

    async def worker(_task: str, _tools: ToolRegistry) -> str:
        await never.wait()
        return "never"

    manager = SubagentManager(registry=ToolRegistry([]), worker=worker)
    agent_id = manager.spawn("hang")
    try:
        with pytest.raises(TimeoutError):
            await manager.wait(agent_id, wait_seconds=0.2)
        assert manager.status(agent_id).value == "running"
        assert not manager._tasks[agent_id].cancelled()
    finally:
        manager.close(agent_id)


@pytest.mark.asyncio
async def test_wait_subagent_tool_returns_timeout_error(tmp_path: Path) -> None:
    never = asyncio.Event()

    async def worker(_task: str, _tools: ToolRegistry) -> str:
        await never.wait()
        return "never"

    manager = SubagentManager(registry=ToolRegistry([]), worker=worker)
    context = make_context(tmp_path)
    spawned = await SpawnSubagentTool(manager).invoke({"task": "hang"}, context)
    agent_id = str(spawned.metadata["agent_id"])
    try:
        result = await WaitSubagentTool(manager).invoke(
            {"agent_id": agent_id, "timeout_seconds": 0.2}, context
        )
        assert result.status is ToolStatus.ERROR
        assert result.metadata["code"] == "timeout"
        assert result.retryable is True
        assert manager.status(agent_id).value == "running"
    finally:
        manager.close(agent_id)


@pytest.mark.asyncio
async def test_subagent_wait_translates_cancelled_task(tmp_path: Path) -> None:
    gate = asyncio.Event()

    async def worker(_task: str, _tools: ToolRegistry) -> str:
        await gate.wait()
        return "done"

    manager = SubagentManager(registry=ToolRegistry([]), worker=worker)
    agent_id = manager.spawn("cancel-me")
    manager.close(agent_id)

    with pytest.raises(SubagentCancelledError):
        await manager.wait(agent_id)
    assert manager.status(agent_id).value == "cancelled"


class _CancellingTool(BaseTool):
    name = "cancelling_tool"
    description = "Raises CancelledError from run()."
    args_model = ReadFileTool.args_model

    async def run(self, arguments: object, context: ToolContext) -> object:
        raise asyncio.CancelledError


@pytest.mark.asyncio
async def test_tool_invoke_converts_cancelled_error_to_error_result(tmp_path: Path) -> None:
    result = await _CancellingTool().invoke({"path": "x"}, make_context(tmp_path))

    assert result.status is ToolStatus.ERROR
    assert result.metadata["code"] == "cancelled"
    assert result.metadata["exception_type"] == "CancelledError"
    assert result.retryable is False


@pytest.mark.asyncio
async def test_registry_denies_mutating_tools_in_plan_mode(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    registry = ToolRegistry([ProposeMemoryTool(store)])
    plan_context = make_context(tmp_path, mode=PermissionMode.PLAN)

    denied = await registry.execute(
        ToolCall(
            id="c1",
            name="propose_memory",
            arguments={
                "kind": MemoryKind.EXPERIENCE.value,
                "title": "title",
                "content": "content",
                "source_session": "session",
            },
        ),
        plan_context,
    )

    assert denied.status is ToolStatus.ERROR
    assert denied.metadata["code"] == "permission_denied"
    assert denied.metadata["mode"] == "plan"
    assert store.list_pending() == []


@pytest.mark.asyncio
async def test_registry_still_runs_mutating_tools_outside_plan_mode(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    registry = ToolRegistry([ProposeMemoryTool(store)])

    allowed = await registry.execute(
        ToolCall(
            id="c1",
            name="propose_memory",
            arguments={
                "kind": MemoryKind.EXPERIENCE.value,
                "title": "title",
                "content": "content",
                "source_session": "session",
            },
        ),
        make_context(tmp_path),
    )

    assert allowed.status is ToolStatus.SUCCESS
    assert len(store.list_pending()) == 1


def _task_registry() -> tuple[ToolRegistry, BackgroundTaskManager, SubagentManager]:
    background = BackgroundTaskManager()

    async def worker(_task: str, _tools: ToolRegistry) -> str:
        return "report"

    subagents = SubagentManager(registry=ToolRegistry([]), worker=worker)
    registry = ToolRegistry(
        [
            StartBackgroundTaskTool(background),
            GetBackgroundTaskTool(background),
            ListBackgroundTasksTool(background),
            StopBackgroundTaskTool(background),
            SpawnSubagentTool(subagents),
            WaitSubagentTool(subagents),
            SubagentStatusTool(subagents),
            CancelSubagentTool(subagents),
        ]
    )
    return registry, background, subagents


@pytest.mark.asyncio
async def test_plan_mode_allows_read_only_task_tools(tmp_path: Path) -> None:
    registry, background, _subagents = _task_registry()
    command = _shell_command(sys.executable, "-c", "import time; time.sleep(0.3)")
    # Seed real ids in default mode, then query them from plan mode.
    setup = make_context(tmp_path, mode=PermissionMode.DEFAULT)
    started = await registry.execute(
        ToolCall(id="s", name="start_background_task", arguments={"command": command}), setup
    )
    spawned = await registry.execute(
        ToolCall(id="p", name="spawn_subagent", arguments={"task": "inspect"}), setup
    )
    task_id = str(started.metadata["task_id"])
    agent_id = str(spawned.metadata["agent_id"])

    plan = make_context(tmp_path, mode=PermissionMode.PLAN)
    try:
        listed = await registry.execute(
            ToolCall(id="l", name="list_background_tasks", arguments={}), plan
        )
        fetched = await registry.execute(
            ToolCall(id="g", name="get_background_task", arguments={"task_id": task_id}), plan
        )
        status = await registry.execute(
            ToolCall(id="o", name="subagent_status", arguments={"agent_id": agent_id}), plan
        )

        assert listed.status is ToolStatus.SUCCESS
        assert fetched.status is ToolStatus.SUCCESS
        assert status.status is ToolStatus.SUCCESS
        assert status.metadata["agent_id"] == agent_id
    finally:
        await background.stop(task_id)


@pytest.mark.asyncio
async def test_plan_mode_still_denies_task_tools_with_side_effects(tmp_path: Path) -> None:
    registry, background, _subagents = _task_registry()
    plan = make_context(tmp_path, mode=PermissionMode.PLAN)
    unknown = "00000000-0000-0000-0000-000000000000"

    for name, arguments in (
        ("start_background_task", {"command": "echo hi"}),
        ("spawn_subagent", {"task": "inspect"}),
        ("cancel_subagent", {"agent_id": unknown}),
        ("stop_background_task", {"task_id": unknown}),
    ):
        result = await registry.execute(ToolCall(id="x", name=name, arguments=arguments), plan)
        assert result.status is ToolStatus.ERROR, f"{name} must stay denied in plan mode"
        assert result.metadata["code"] == "permission_denied"
        assert result.metadata["mode"] == "plan"

    # The centralised gate must deny before any side effect happens.
    assert background.list_tasks() == []


def test_read_only_task_tools_are_visible_to_subagents() -> None:
    registry, _background, _subagents = _task_registry()

    readable = set(registry.readonly().names)

    assert {"get_background_task", "list_background_tasks", "subagent_status"} <= readable
    # Genuine side effects stay hidden from read-only subagents.
    assert not {"start_background_task", "cancel_subagent", "stop_background_task"} & readable
