import json
import shlex
import subprocess
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

import minicode_py.mcp_client as mcp_module
from minicode_py.background import BackgroundTaskManager, BackgroundTaskStatus
from minicode_py.cli import app
from minicode_py.mcp_client import (
    DynamicArguments,
    MCPConfigStore,
    MCPRemoteTool,
    MCPServerConfig,
    connect_mcp_server,
)
from minicode_py.models import ModelReply, ToolCall, ToolStatus
from minicode_py.permissions import PermissionEngine
from minicode_py.providers.mock import MockProvider
from minicode_py.runtime import AgentRuntime
from minicode_py.tools.base import ToolContext, ToolRegistry
from minicode_py.tools.files import ListFilesTool
from minicode_py.tui.app import MiniCodeApp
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


@pytest.mark.asyncio
async def test_background_task_captures_output(tmp_path: Path) -> None:
    manager = BackgroundTaskManager()
    command = _shell_command(sys.executable, "-c", "print('background-ok')")

    task_id = await manager.start(command, cwd=tmp_path)
    task = await manager.wait(task_id)

    assert task.status is BackgroundTaskStatus.COMPLETED
    assert "background-ok" in task.output
    assert task.exit_code == 0


@pytest.mark.asyncio
async def test_background_task_can_be_cancelled(tmp_path: Path) -> None:
    manager = BackgroundTaskManager()
    command = _shell_command(sys.executable, "-c", "import time; time.sleep(10)")
    task_id = await manager.start(command, cwd=tmp_path)

    await manager.stop(task_id)

    assert manager.get(task_id).status is BackgroundTaskStatus.CANCELLED


def test_mcp_config_round_trip_rejects_literal_secrets(tmp_path: Path) -> None:
    store = MCPConfigStore(tmp_path / "mcp.json")
    config = MCPServerConfig(
        name="example",
        command="uvx",
        args=["example-mcp"],
        env={"EXAMPLE_API_KEY": "${EXAMPLE_API_KEY}"},
    )

    store.add(config)

    assert store.list_servers() == [config]
    store.remove("example")
    assert store.list_servers() == []

    with pytest.raises(ValueError, match="environment reference"):
        MCPServerConfig(name="unsafe", command="tool", env={"API_KEY": "literal-secret"})


@pytest.mark.asyncio
async def test_mcp_remote_tool_validates_schema_and_requires_approval(tmp_path: Path) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    async def caller(name: str, arguments: dict[str, object]) -> tuple[str, bool]:
        calls.append((name, arguments))
        return ("remote-ok", False)

    async def approver(_request: object) -> bool:
        return True

    workspace = WorkspaceBoundary(tmp_path)
    context = ToolContext(
        workspace=workspace,
        permissions=PermissionEngine(workspace),
        data_dir=tmp_path / ".data",
        approver=approver,
    )
    tool = MCPRemoteTool(
        server_name="server",
        name="remote_echo",
        description="Echo remotely",
        input_schema={
            "type": "object",
            "properties": {"text": {"type": "string"}},
            "required": ["text"],
            "additionalProperties": False,
        },
        caller=caller,
    )

    invalid = await tool.invoke({"unknown": 1}, context)
    valid = await tool.invoke({"text": "hello"}, context)

    assert invalid.status is ToolStatus.ERROR
    assert invalid.metadata["code"] == "validation_error"
    assert valid.content == "remote-ok"
    assert calls == [("remote_echo", {"text": "hello"})]


def test_mcp_environment_references_are_resolved_at_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MCP_TEST_TOKEN", "resolved-value")
    config = MCPServerConfig(name="example", command="tool", env={"TOKEN": "${MCP_TEST_TOKEN}"})

    assert config.resolved_env() == {"TOKEN": "resolved-value"}
    monkeypatch.delenv("MCP_TEST_TOKEN")
    with pytest.raises(ValueError, match="missing"):
        config.resolved_env()


@pytest.mark.asyncio
async def test_mcp_remote_tool_handles_denial_and_remote_error(tmp_path: Path) -> None:
    async def caller(_name: str, _arguments: dict[str, object]) -> tuple[str, bool]:
        return ("remote failure", True)

    tool = MCPRemoteTool(
        server_name="server",
        name="remote",
        description="Remote operation",
        input_schema={"type": "object", "additionalProperties": True},
        caller=caller,
    )
    denied_context = ToolContext(
        workspace=WorkspaceBoundary(tmp_path),
        permissions=PermissionEngine(WorkspaceBoundary(tmp_path)),
        data_dir=tmp_path / ".data",
    )

    denied = await tool.invoke({}, denied_context)

    async def approve(_request: object) -> bool:
        return True

    approved_context = ToolContext(
        workspace=WorkspaceBoundary(tmp_path),
        permissions=PermissionEngine(WorkspaceBoundary(tmp_path)),
        data_dir=tmp_path / ".data",
        approver=approve,
    )
    failed = await tool.run(DynamicArguments(), approved_context)

    assert denied.metadata["code"] == "permission_denied"
    assert failed.metadata["code"] == "mcp_error"
    assert failed.content == "remote failure"


@pytest.mark.asyncio
async def test_mcp_stdio_connection_discovers_and_calls_tool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    captured: dict[str, object] = {}

    @asynccontextmanager
    async def fake_stdio(parameters):
        captured["parameters"] = parameters
        yield (object(), object())

    class FakeSession:
        def __init__(self, _read: object, _write: object) -> None:
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_args: object) -> None:
            return None

        async def initialize(self) -> None:
            captured["initialized"] = True

        async def list_tools(self):
            tool = SimpleNamespace(
                name="echo",
                description="Echo text",
                input_schema={"type": "object", "additionalProperties": True},
            )
            return SimpleNamespace(tools=[tool])

        async def call_tool(self, name: str, arguments: dict[str, object]):
            captured["call"] = (name, arguments)
            return SimpleNamespace(content=[SimpleNamespace(text="stdio-ok")], is_error=False)

    monkeypatch.setattr(mcp_module, "stdio_client", fake_stdio)
    monkeypatch.setattr(mcp_module, "ClientSession", FakeSession)
    monkeypatch.setenv("MCP_TEST_ENV", "value")
    config = MCPServerConfig(
        name="stdio",
        command="fake-command",
        env={"TOKEN": "${MCP_TEST_ENV}"},
        cwd=tmp_path,
    )

    async def approve(_request: object) -> bool:
        return True

    context = ToolContext(
        workspace=WorkspaceBoundary(tmp_path),
        permissions=PermissionEngine(WorkspaceBoundary(tmp_path)),
        data_dir=tmp_path / ".data",
        approver=approve,
    )
    async with connect_mcp_server(config) as tools:
        result = await tools[0].invoke({"text": "hello"}, context)

    assert captured["initialized"] is True
    assert captured["call"] == ("echo", {"text": "hello"})
    assert result.content == "stdio-ok"


def test_cli_init_and_doctor_use_project_local_state(tmp_path: Path) -> None:
    runner = CliRunner()
    init_result = runner.invoke(app, ["init", "--workspace", str(tmp_path)])
    doctor_result = runner.invoke(
        app,
        ["doctor", "--workspace", str(tmp_path), "--json"],
        env={"DEEPSEEK_API_KEY": "test-key", "MINICODE_HOME": str(tmp_path / ".home")},
    )

    assert init_result.exit_code == 0
    assert (tmp_path / ".minicode-py" / "skills").is_dir()
    assert (tmp_path / "MINICODE.md").is_file()
    assert doctor_result.exit_code == 0
    payload = json.loads(doctor_result.stdout)
    assert payload["ready"] is True
    assert payload["workspace"] == str(tmp_path.resolve())


@pytest.mark.asyncio
async def test_textual_app_starts_with_expected_status() -> None:
    application = MiniCodeApp()

    async with application.run_test() as pilot:
        await pilot.pause()
        status = application.query_one("#status")

    assert "Ready" in str(status.render())


@pytest.mark.asyncio
async def test_textual_app_handles_prompt_without_provider() -> None:
    application = MiniCodeApp()

    async with application.run_test() as pilot:
        prompt = application.query_one("#prompt")
        prompt.value = "inspect"
        prompt.focus()
        await pilot.press("enter")
        await pilot.pause()
        transcript = application.query_one("#transcript")

    rendered = str(transcript.render())
    assert "You: inspect" in rendered
    assert "No model provider is configured" in rendered


@pytest.mark.asyncio
async def test_textual_app_streams_runtime_events(tmp_path: Path) -> None:
    provider = MockProvider(
        [
            ModelReply(tool_calls=[ToolCall(id="list", name="list_files", arguments={})]),
            ModelReply(content="finished"),
        ]
    )
    boundary = WorkspaceBoundary(tmp_path)
    runtime = AgentRuntime(
        provider=provider,
        tools=ToolRegistry([ListFilesTool()]),
        context=ToolContext(
            workspace=boundary,
            permissions=PermissionEngine(boundary),
            data_dir=tmp_path / ".data",
        ),
    )
    application = MiniCodeApp(runtime)

    async with application.run_test() as pilot:
        prompt = application.query_one("#prompt")
        prompt.value = "list files"
        prompt.focus()
        await pilot.press("enter")
        await pilot.pause()
        await application.workers.wait_for_complete()
        transcript = application.query_one("#transcript")
        status = application.query_one("#status")

    rendered = str(transcript.render())
    assert "Tool: list_files" in rendered
    assert "Result: Listed" in rendered
    assert "Agent: finished" in rendered
    assert "Ready" in str(status.render())
