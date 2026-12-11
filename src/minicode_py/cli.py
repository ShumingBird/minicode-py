from __future__ import annotations

import asyncio
import json
import os
import platform
import sys
import threading
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.prompt import Confirm
from rich.table import Table

from minicode_py.background import BackgroundTaskManager
from minicode_py.config import AppConfig, ConfigError
from minicode_py.context import ContextManager
from minicode_py.credentials import CredentialStore
from minicode_py.mcp_client import MCPConfigStore, MCPServerConfig
from minicode_py.memory import MemoryStore
from minicode_py.models import EventType, RuntimeEvent
from minicode_py.paths import data_home, workspace_data_dir
from minicode_py.permissions import ActionRequest, PermissionEngine, PermissionMode
from minicode_py.providers.openai_compatible import OpenAICompatibleProvider
from minicode_py.runtime import AgentRuntime, RuntimeConfig
from minicode_py.sessions import SessionStore
from minicode_py.skills import SkillCatalog, SkillProposalStore
from minicode_py.subagents import SubagentManager
from minicode_py.tools.base import ToolContext, ToolRegistry
from minicode_py.tools.extensions import (
    LoadSkillTool,
    ProposeMemoryTool,
    ProposeSkillTool,
    RankSkillsTool,
    ReviewMemoryTool,
    ReviewSkillTool,
    SearchMemoryTool,
)
from minicode_py.tools.files import (
    ListFilesTool,
    ReadFileTool,
    ReplaceTextTool,
    SearchTextTool,
    WriteFileTool,
)
from minicode_py.tools.shell import RunCommandTool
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
from minicode_py.tui.app import MiniCodeApp
from minicode_py.workspace import WorkspaceBoundary

console = Console()
app = typer.Typer(no_args_is_help=True, help="A Python coding-agent runtime.")
sessions_app = typer.Typer(help="Inspect persisted sessions.")
memory_app = typer.Typer(help="Review and search long-term memory.")
skills_app = typer.Typer(help="Inspect project and user skills.")
mcp_app = typer.Typer(help="Manage stdio MCP servers.")
app.add_typer(sessions_app, name="sessions")
app.add_typer(memory_app, name="memory")
app.add_typer(skills_app, name="skills")
app.add_typer(mcp_app, name="mcp")

WorkspaceOption = Annotated[Path, typer.Option("--workspace", "-w", resolve_path=True)]
DEFAULT_WORKSPACE = Path.cwd()


def _warn_skill_errors(skills: SkillCatalog) -> None:
    """Report unusable SKILL.md files on stderr without failing the command."""
    for _path, message in skills.errors:
        typer.echo(f"Warning: unusable skill skipped — {message}", err=True)


def _project_paths(workspace: Path) -> tuple[Path, SessionStore, MemoryStore, SkillCatalog]:
    workspace = workspace.resolve()
    project_data = workspace_data_dir(workspace)
    sessions = SessionStore(project_data / "sessions", workspace=workspace)
    memory = MemoryStore(project_data / "memory.db")
    skills = SkillCatalog([data_home() / "skills", workspace / ".minicode-py" / "skills"])
    skills.scan()
    _warn_skill_errors(skills)
    return project_data, sessions, memory, skills


def _build_runtime(
    workspace: Path,
    *,
    auto_approve: bool,
    session_id: str | None = None,
    approver: Callable[[ActionRequest], Awaitable[bool]] | None = None,
    api_key: str | None = None,
    provider: str = "deepseek",
    base_url: str | None = None,
    model: str | None = None,
    profile: str = "default",
    credential_store: CredentialStore | None = None,
    prefer_credentials: bool = False,
    cancel_event: threading.Event | None = None,
    permission_mode: PermissionMode | None = None,
) -> AgentRuntime:
    project_data, sessions, memory, skills = _project_paths(workspace)
    config = AppConfig.default(
        data_dir=project_data,
        provider=provider,
        base_url=base_url,
        model=model,
        profile=profile,
        api_key_override=api_key,
        credential_store=credential_store,
        prefer_credentials=prefer_credentials,
    )
    model_provider = OpenAICompatibleProvider(
        api_key=config.provider.api_key,
        base_url=config.provider.base_url,
        model=config.provider.model,
    )
    boundary = WorkspaceBoundary(workspace)
    permissions = PermissionEngine(
        boundary,
        mode=permission_mode or (PermissionMode.AUTO if auto_approve else PermissionMode.DEFAULT),
    )

    async def rich_approver(request: ActionRequest) -> bool:
        return Confirm.ask(f"Approve {request}", default=False)

    effective_approver = approver or rich_approver

    context = ToolContext(
        workspace=boundary,
        permissions=permissions,
        data_dir=project_data,
        approver=effective_approver,
    )
    skill_proposals = SkillProposalStore(project_data / "skill-proposals")
    base_tools = [
        ListFilesTool(),
        SearchTextTool(),
        ReadFileTool(),
        WriteFileTool(),
        ReplaceTextTool(),
        RunCommandTool(),
        SearchMemoryTool(memory),
        ProposeMemoryTool(memory),
        ReviewMemoryTool(memory),
        RankSkillsTool(skills),
        LoadSkillTool(skills),
        ProposeSkillTool(skill_proposals),
        ReviewSkillTool(skill_proposals, boundary.root / ".minicode-py" / "skills"),
    ]
    base_registry = ToolRegistry(base_tools)
    background = BackgroundTaskManager()

    async def subagent_worker(task: str, readonly_tools: ToolRegistry) -> str:
        subagent_runtime = AgentRuntime(
            provider=model_provider,
            tools=readonly_tools,
            context=context,
            config=RuntimeConfig(
                max_steps=12,
                system_prompt=(
                    "You are a read-only MiniCode-Py research subagent. Inspect evidence with "
                    "the available tools, do not modify state, and return a concise report to "
                    "the root agent."
                ),
            ),
        )
        async for event in subagent_runtime.run(task):
            if event.type is EventType.FINAL:
                return event.content
            if event.type is EventType.ERROR:
                raise RuntimeError(event.content)
        raise RuntimeError("Subagent finished without a final report")

    subagents = SubagentManager(registry=base_registry, worker=subagent_worker, max_concurrency=3)
    tools = ToolRegistry(
        [
            *base_tools,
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
    if session_id is None:
        active_session = sessions.create()
    else:
        try:
            sessions.resume(session_id)
        except KeyError as exc:
            raise ConfigError(f"Unknown session: {session_id}") from exc
        active_session = session_id
    return AgentRuntime(
        provider=model_provider,
        tools=tools,
        context=context,
        session_store=sessions,
        session_id=active_session,
        context_manager=ContextManager(data_dir=project_data, context_window=64_000),
        cancel_event=cancel_event,
    )


@app.command("init")
def initialize(workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    """Initialize project-local MiniCode-Py instructions and skills."""
    workspace = workspace.resolve()
    project_dir = workspace / ".minicode-py"
    (project_dir / "skills").mkdir(parents=True, exist_ok=True)
    instructions = workspace / "MINICODE.md"
    if not instructions.exists():
        instructions.write_text(
            "# MiniCode-Py Project Instructions\n\n"
            "## Architecture\n\nDescribe the project architecture here.\n\n"
            "## Verification\n\nList build, lint, and test commands here.\n",
            encoding="utf-8",
        )
    config_path = project_dir / "config.toml"
    if not config_path.exists():
        config_path.write_text(
            '[provider]\ntype = "openai_compatible"\n'
            'base_url = "https://api.deepseek.com"\nmodel = "deepseek-chat"\n'
            'api_key_env = "DEEPSEEK_API_KEY"\n',
            encoding="utf-8",
        )
    console.print(f"Initialized MiniCode-Py in {workspace}")


@app.command()
def doctor(
    workspace: WorkspaceOption = DEFAULT_WORKSPACE,
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Check the local runtime, workspace, and model credentials."""
    workspace = workspace.resolve()
    checks = {
        "python_3_12": sys.version_info >= (3, 12),
        "workspace_exists": workspace.is_dir(),
        "initialized": (workspace / ".minicode-py").is_dir(),
        "api_key": bool(os.getenv("DEEPSEEK_API_KEY")),
    }
    payload = {
        "ready": all(checks.values()),
        "workspace": str(workspace),
        "python": platform.python_version(),
        "checks": checks,
    }
    if json_output:
        typer.echo(json.dumps(payload, ensure_ascii=False))
    else:
        table = Table(title="MiniCode-Py doctor")
        table.add_column("Check")
        table.add_column("Status")
        for name, passed in checks.items():
            table.add_row(name, "PASS" if passed else "FAIL")
        console.print(table)
    if not payload["ready"]:
        raise typer.Exit(code=1)


async def _run_chat(runtime: AgentRuntime, task: str, *, json_output: bool) -> int:
    exit_code = 0
    async for event in runtime.run(task):
        if json_output:
            typer.echo(event.model_dump_json())
        else:
            _render_event(event)
        if event.type is EventType.ERROR:
            exit_code = 1
    return exit_code


def _render_event(event: RuntimeEvent) -> None:
    if event.type is EventType.TOOL_CALL and event.tool_call is not None:
        console.print(f"[cyan]tool[/cyan] {event.tool_call.name}")
    elif event.type is EventType.TOOL_RESULT and event.tool_result is not None:
        console.print(f"[dim]{event.tool_result.summary}[/dim]")
    elif event.type is EventType.FINAL:
        console.print(event.content)
    elif event.type is EventType.ERROR:
        console.print(f"[red]{event.content}[/red]")


@app.command()
def chat(
    task: Annotated[str, typer.Argument(help="Coding task for the agent")],
    workspace: WorkspaceOption = DEFAULT_WORKSPACE,
    resume: Annotated[str | None, typer.Option("--resume")] = None,
    auto_approve: Annotated[bool, typer.Option("--auto-approve")] = False,
    json_output: Annotated[bool, typer.Option("--json")] = False,
) -> None:
    """Run one coding-agent task."""
    try:
        runtime = _build_runtime(workspace, auto_approve=auto_approve, session_id=resume)
    except ConfigError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    raise typer.Exit(code=asyncio.run(_run_chat(runtime, task, json_output=json_output)))


@app.command("tui")
def launch_tui(
    workspace: WorkspaceOption = DEFAULT_WORKSPACE,
    auto_approve: Annotated[bool, typer.Option("--auto-approve")] = False,
) -> None:
    """Launch the full-screen terminal interface."""
    try:
        runtime = _build_runtime(workspace, auto_approve=auto_approve)
    except ConfigError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=2) from exc
    MiniCodeApp(runtime).run()


@app.command("desktop")
def launch_desktop(
    workspace: WorkspaceOption = DEFAULT_WORKSPACE,
) -> None:
    """Launch the native desktop interface."""
    try:
        from minicode_py.desktop import DesktopApp

        DesktopApp(workspace.resolve()).run()
    except ImportError as exc:
        console.print(f"[red]Desktop dependencies are unavailable: {exc}[/red]")
        raise typer.Exit(code=2) from exc


@sessions_app.command("list")
def list_sessions(workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, sessions, _, _ = _project_paths(workspace)
    for session in sessions.list_sessions():
        typer.echo(f"{session.id}\t{session.name}\t{session.created_at.isoformat()}")


@sessions_app.command("show")
def show_session(session_id: str, workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, sessions, _, _ = _project_paths(workspace)
    for event in sessions.load(session_id):
        typer.echo(event.model_dump_json())


@sessions_app.command("search")
def search_sessions(query: str, workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, sessions, _, _ = _project_paths(workspace)
    for hit in sessions.search(query):
        typer.echo(f"{hit.session_id}\t{hit.event_type.value}\t{hit.content}")


@sessions_app.command("fork")
def fork_session(session_id: str, workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, sessions, _, _ = _project_paths(workspace)
    typer.echo(sessions.fork(session_id))


@sessions_app.command("delete")
def delete_session(session_id: str, workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, sessions, _, _ = _project_paths(workspace)
    sessions.delete(session_id)


@memory_app.command("search")
def search_memory(query: str, workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, _, memory, _ = _project_paths(workspace)
    for record in memory.search(query):
        typer.echo(f"{record.id}\t{record.title}\t{record.content}")


@memory_app.command("list")
def list_memory(workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, _, memory, _ = _project_paths(workspace)
    for record in memory.list_pending():
        typer.echo(f"{record.id}\t{record.title}\tpending")


@memory_app.command("approve")
def approve_memory(memory_id: str, workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, _, memory, _ = _project_paths(workspace)
    memory.approve(memory_id)


@memory_app.command("reject")
def reject_memory(memory_id: str, workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, _, memory, _ = _project_paths(workspace)
    memory.reject(memory_id)


@skills_app.command("list")
def list_skills(workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, _, _, skills = _project_paths(workspace)
    for skill in skills.scan():
        typer.echo(f"{skill.name}\t{skill.description}")
    for path, message in skills.errors:
        typer.echo(f"{path.parent.name}\tinvalid\t{message}")


@skills_app.command("validate")
def validate_skills(workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    _, _, _, skills = _project_paths(workspace)
    valid = skills.scan()
    invalid = len(skills.errors)
    typer.echo(f"Validated {len(valid)} skills")
    if invalid:
        typer.echo(f"Found {invalid} invalid skills")


@skills_app.command("proposals")
def list_skill_proposals(workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    project_data, _, _, _ = _project_paths(workspace)
    for proposal in SkillProposalStore(project_data / "skill-proposals").list_pending():
        typer.echo(f"{proposal.id}\t{proposal.name}\tpending")


@skills_app.command("approve")
def approve_skill_proposal(
    proposal_id: str, workspace: WorkspaceOption = DEFAULT_WORKSPACE
) -> None:
    project_data, _, _, _ = _project_paths(workspace)
    destination = workspace.resolve() / ".minicode-py" / "skills"
    path = SkillProposalStore(project_data / "skill-proposals").approve(proposal_id, destination)
    typer.echo(path)


@skills_app.command("reject")
def reject_skill_proposal(proposal_id: str, workspace: WorkspaceOption = DEFAULT_WORKSPACE) -> None:
    project_data, _, _, _ = _project_paths(workspace)
    SkillProposalStore(project_data / "skill-proposals").reject(proposal_id)


def _mcp_store() -> MCPConfigStore:
    return MCPConfigStore(data_home() / "mcp.json")


@mcp_app.command("add")
def add_mcp(
    name: str,
    command: str,
    args: Annotated[list[str] | None, typer.Option("--arg")] = None,
) -> None:
    _mcp_store().add(MCPServerConfig(name=name, command=command, args=args or []))


@mcp_app.command("list")
def list_mcp() -> None:
    for server in _mcp_store().list_servers():
        typer.echo(f"{server.name}\t{server.command}\t{' '.join(server.args)}")


@mcp_app.command("remove")
def remove_mcp(name: str) -> None:
    _mcp_store().remove(name)


if __name__ == "__main__":
    app()
