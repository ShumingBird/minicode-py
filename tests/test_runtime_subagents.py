import asyncio
from pathlib import Path

import pytest

from minicode_py.context import ContextManager
from minicode_py.models import EventType, ModelReply, ModelUsage, ToolCall
from minicode_py.permissions import PermissionEngine
from minicode_py.providers.mock import MockProvider
from minicode_py.runtime import AgentRuntime, RuntimeConfig
from minicode_py.sessions import SessionStore
from minicode_py.subagents import (
    SubagentCancelledError,
    SubagentLimitError,
    SubagentManager,
)
from minicode_py.tools.base import ToolContext, ToolRegistry
from minicode_py.tools.files import ListFilesTool, ReadFileTool, WriteFileTool
from minicode_py.workspace import WorkspaceBoundary


def make_context(tmp_path: Path) -> ToolContext:
    workspace = WorkspaceBoundary(tmp_path)
    return ToolContext(
        workspace=workspace,
        permissions=PermissionEngine(workspace),
        data_dir=tmp_path / ".data",
    )


@pytest.mark.asyncio
async def test_agent_runtime_executes_tool_then_finishes(tmp_path: Path) -> None:
    (tmp_path / "README.md").write_text("hello\n", encoding="utf-8")
    provider = MockProvider(
        [
            ModelReply(
                tool_calls=[
                    ToolCall(id="call-1", name="read_file", arguments={"path": "README.md"})
                ]
            ),
            ModelReply(content="The README says hello."),
        ]
    )
    runtime = AgentRuntime(
        provider=provider,
        tools=ToolRegistry([ReadFileTool()]),
        context=make_context(tmp_path),
        config=RuntimeConfig(max_steps=5),
    )

    events = [event async for event in runtime.run("Inspect the README")]

    assert [event.type for event in events] == [
        EventType.PROGRESS,
        EventType.TOOL_CALL,
        EventType.TOOL_RESULT,
        EventType.FINAL,
    ]
    assert events[-1].content == "The README says hello."
    assert len(provider.requests) == 2


@pytest.mark.asyncio
async def test_agent_runtime_stops_at_step_limit(tmp_path: Path) -> None:
    provider = MockProvider(
        [ModelReply(tool_calls=[ToolCall(id="loop", name="list_files", arguments={})])] * 3
    )
    runtime = AgentRuntime(
        provider=provider,
        tools=ToolRegistry([ListFilesTool()]),
        context=make_context(tmp_path),
        config=RuntimeConfig(max_steps=2),
    )

    events = [event async for event in runtime.run("loop")]

    assert events[-1].type is EventType.ERROR
    assert events[-1].metadata["code"] == "step_limit"


@pytest.mark.asyncio
async def test_subagents_receive_read_only_registry(tmp_path: Path) -> None:
    seen_tools: list[set[str]] = []

    async def worker(task: str, tools: ToolRegistry) -> str:
        seen_tools.append(set(tools.names))
        return f"report:{task}"

    registry = ToolRegistry([ReadFileTool(), WriteFileTool()])
    manager = SubagentManager(registry=registry, worker=worker, max_concurrency=3)

    agent_id = manager.spawn("inspect")
    report = await manager.wait(agent_id)

    assert report == "report:inspect"
    assert seen_tools == [{"read_file"}]


@pytest.mark.asyncio
async def test_subagent_limit_and_cancellation() -> None:
    gate = asyncio.Event()

    async def worker(_task: str, _tools: ToolRegistry) -> str:
        await gate.wait()
        return "done"

    manager = SubagentManager(registry=ToolRegistry([]), worker=worker, max_concurrency=3)
    ids = [manager.spawn(str(index)) for index in range(3)]

    with pytest.raises(SubagentLimitError):
        manager.spawn("fourth")

    manager.close(ids[0])
    gate.set()
    await asyncio.gather(*(manager.wait(agent_id) for agent_id in ids[1:]))
    assert manager.status(ids[0]).value == "cancelled"


@pytest.mark.asyncio
async def test_wait_translates_cancelled_worker_into_subagent_cancelled_error() -> None:
    gate = asyncio.Event()

    async def worker(_task: str, _tools: ToolRegistry) -> str:
        await gate.wait()
        return "done"

    manager = SubagentManager(registry=ToolRegistry([]), worker=worker)
    agent_id = manager.spawn("cancel-me")
    manager.close(agent_id)

    # A cancelled worker must not surface as asyncio.CancelledError, which is
    # reserved for cancelling the awaiting task and escapes ``except Exception``.
    with pytest.raises(SubagentCancelledError):
        await manager.wait(agent_id)
    assert manager.status(agent_id).value == "cancelled"


@pytest.mark.asyncio
async def test_worker_cancellation_sets_cancelled_status_before_wait() -> None:
    gate = asyncio.Event()

    async def worker(_task: str, _tools: ToolRegistry) -> str:
        await gate.wait()
        return "done"

    manager = SubagentManager(registry=ToolRegistry([]), worker=worker)
    agent_id = manager.spawn("cancel-me")
    manager.close(agent_id)
    await asyncio.sleep(0)

    # _run records the cancellation itself; close() is no longer the only path.
    assert manager.status(agent_id).value == "cancelled"


@pytest.mark.asyncio
async def test_wait_timeout_leaves_the_worker_running() -> None:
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
        assert manager._tasks[agent_id].cancelled() is False
    finally:
        manager.close(agent_id)


@pytest.mark.asyncio
async def test_repeated_threshold_crossings_write_one_compaction_event(tmp_path: Path) -> None:
    sessions = SessionStore(tmp_path / "sessions", workspace=tmp_path)
    session_id = sessions.create()
    # Four consecutive steps all report usage above the 0.8 threshold.
    replies = [
        ModelReply(
            tool_calls=[ToolCall(id=f"c{index}", name="list_files", arguments={"path": "."})],
            usage=ModelUsage(prompt_tokens=900, completion_tokens=20),
        )
        for index in range(3)
    ]
    replies.append(
        ModelReply(content="done", usage=ModelUsage(prompt_tokens=900, completion_tokens=5))
    )
    runtime = AgentRuntime(
        provider=MockProvider(replies),
        tools=ToolRegistry([]),
        context=make_context(tmp_path),
        session_store=sessions,
        session_id=session_id,
        context_manager=ContextManager(
            data_dir=tmp_path / ".data", context_window=1000, keep_recent=2
        ),
    )

    _events = [event async for event in runtime.run("task")]

    compaction = [e for e in sessions.load(session_id) if e.type.value == "compaction"]
    assert len(compaction) == 1
    assert sum("Compacted context." in event.content for event in sessions.load(session_id)) == 1
