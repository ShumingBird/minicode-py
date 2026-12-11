import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from minicode_py.cli import _build_runtime, _project_paths, app
from minicode_py.memory import MemoryKind
from minicode_py.models import SessionEvent
from minicode_py.permissions import ActionKind, ActionRequest


def test_runtime_builder_registers_root_task_tools(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("MINICODE_HOME", str(tmp_path / ".home"))

    runtime = _build_runtime(tmp_path, auto_approve=False)

    assert {
        "start_background_task",
        "get_background_task",
        "list_background_tasks",
        "stop_background_task",
        "spawn_subagent",
        "wait_subagent",
        "subagent_status",
        "cancel_subagent",
    }.issubset(runtime.tools.names)


@pytest.mark.asyncio
async def test_auto_mode_still_prompts_for_network(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    prompts: list[object] = []
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("MINICODE_HOME", str(tmp_path / ".home"))
    monkeypatch.setattr(
        "minicode_py.cli.Confirm.ask",
        lambda request, default=False: prompts.append(request) or False,
    )
    runtime = _build_runtime(tmp_path, auto_approve=True)

    approved = await runtime.context.authorize(
        ActionRequest(kind=ActionKind.NETWORK, target="mcp:remote")
    )

    assert approved is False
    assert prompts


def test_cli_session_memory_and_skill_commands(monkeypatch, tmp_path: Path) -> None:
    runner = CliRunner()
    home = tmp_path / ".home"
    monkeypatch.setenv("MINICODE_HOME", str(home))
    env = {"MINICODE_HOME": str(home)}
    assert runner.invoke(app, ["init", "--workspace", str(tmp_path)], env=env).exit_code == 0
    _, sessions, memory, _ = _project_paths(tmp_path)

    session_id = sessions.create(name="cli-session")
    sessions.append(session_id, SessionEvent.user("remember this"))
    listed = runner.invoke(app, ["sessions", "list", "-w", str(tmp_path)], env=env)
    shown = runner.invoke(app, ["sessions", "show", session_id, "-w", str(tmp_path)], env=env)
    forked = runner.invoke(app, ["sessions", "fork", session_id, "-w", str(tmp_path)], env=env)

    assert listed.exit_code == 0 and "cli-session" in listed.stdout
    assert shown.exit_code == 0 and "remember this" in shown.stdout
    assert forked.exit_code == 0
    assert sessions.load(forked.stdout.strip())[0].content == "remember this"
    assert (
        runner.invoke(
            app, ["sessions", "delete", session_id, "-w", str(tmp_path)], env=env
        ).exit_code
        == 0
    )

    memory_id = memory.propose(
        kind=MemoryKind.EXPERIENCE,
        title="CLI memory",
        content="Searchable CLI memory content",
        source_session="cli",
    )
    pending = runner.invoke(app, ["memory", "list", "-w", str(tmp_path)], env=env)
    approved = runner.invoke(app, ["memory", "approve", memory_id, "-w", str(tmp_path)], env=env)
    searched = runner.invoke(app, ["memory", "search", "Searchable", "-w", str(tmp_path)], env=env)
    rejected_id = memory.propose(
        kind=MemoryKind.FAILURE,
        title="Reject me",
        content="Rejected content",
        source_session="cli",
    )
    rejected = runner.invoke(app, ["memory", "reject", rejected_id, "-w", str(tmp_path)], env=env)

    assert memory_id in pending.stdout
    assert approved.exit_code == 0
    assert "CLI memory" in searched.stdout
    assert rejected.exit_code == 0

    skill_dir = tmp_path / ".minicode-py" / "skills" / "cli-skill"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: cli-skill\ndescription: CLI test skill\ntags: [cli]\n---\nUse it.\n",
        encoding="utf-8",
    )
    skills_list = runner.invoke(app, ["skills", "list", "-w", str(tmp_path)], env=env)
    skills_validate = runner.invoke(app, ["skills", "validate", "-w", str(tmp_path)], env=env)

    assert "cli-skill" in skills_list.stdout
    assert "Validated 1 skills" in skills_validate.stdout


def test_cli_mcp_commands_store_project_local_config(tmp_path: Path) -> None:
    runner = CliRunner()
    env = {"MINICODE_HOME": str(tmp_path / ".home")}

    added = runner.invoke(app, ["mcp", "add", "example", "uvx", "--arg", "demo"], env=env)
    listed = runner.invoke(app, ["mcp", "list"], env=env)
    removed = runner.invoke(app, ["mcp", "remove", "example"], env=env)
    empty = runner.invoke(app, ["mcp", "list"], env=env)

    assert added.exit_code == 0
    assert "example\tuvx\tdemo" in listed.stdout
    assert removed.exit_code == 0
    assert empty.stdout == ""
    payload = json.loads((tmp_path / ".home" / "mcp.json").read_text(encoding="utf-8"))
    assert payload == []


def test_cli_chat_and_tui_report_missing_provider_key(tmp_path: Path) -> None:
    runner = CliRunner()
    env = {"MINICODE_HOME": str(tmp_path / ".home"), "DEEPSEEK_API_KEY": ""}

    chat = runner.invoke(app, ["chat", "hello", "-w", str(tmp_path)], env=env)
    tui = runner.invoke(app, ["tui", "-w", str(tmp_path)], env=env)

    assert chat.exit_code == 2
    assert tui.exit_code == 2
    assert "DEEPSEEK_API_KEY" in chat.stdout
    assert "DEEPSEEK_API_KEY" in tui.stdout


def test_cli_rejects_unknown_resume_session(tmp_path: Path) -> None:
    runner = CliRunner()
    env = {
        "MINICODE_HOME": str(tmp_path / ".home"),
        "DEEPSEEK_API_KEY": "test-key",
    }

    result = runner.invoke(
        app,
        ["chat", "continue", "-w", str(tmp_path), "--resume", "missing-session"],
        env=env,
    )

    assert result.exit_code == 2
    assert "Unknown session" in result.stdout
