# MiniCode-Py

MiniCode-Py is an independently implemented Python 3.12 coding-agent runtime. It
combines a typed asynchronous Agent Loop with Pydantic Tool Calling, explicit
workspace permissions, resumable JSONL sessions, context compaction, FTS5 memory
and session search, Skills, prompt-cache accounting, MCP tools, and read-only
subagents.

The first live provider is the DeepSeek OpenAI-compatible API. The provider is an
abstraction, so a deterministic MockProvider is used by the test suite and local
benchmarks. The Rich CLI is the stable surface; a Textual shell is available for
interactive use. An optional native desktop client is also available through
Tkinter. It reuses the same AgentRuntime and permission system while running
model calls in a background thread and showing write/Shell/network approvals as
desktop dialogs. See [docs/DESKTOP.md](docs/DESKTOP.md).

## Quick start

```powershell
cd path\to\MiniCode   # the checkout you cloned
uv sync --all-extras
$env:DEEPSEEK_API_KEY = "your-key"
$env:MINICODE_HOME = (Join-Path (Get-Location) ".minicode-py-data")
uv run minicode-py init --workspace .
uv run minicode-py doctor --workspace .
uv run minicode-py chat "Inspect the repository and summarize the test setup" --workspace .
```

Use `--auto-approve` only in a disposable workspace. The default mode prompts
before writes, shell commands, and network/MCP calls. `--json` emits one
structured JSON event per line for automation.

Useful commands:

```text
minicode-py sessions list|show|search|fork|delete
minicode-py memory search|list|approve|reject
minicode-py skills list|validate|proposals|approve|reject
minicode-py mcp add|list|remove
minicode-py tui
minicode-py desktop
```

Set `MINICODE_HOME` as shown above to keep sessions, Memory, Skill proposals, and
MCP configuration inside this repository. The repository setup also keeps `uv`
caches, the virtual environment, pytest temporary files, and build output inside
the project directory.

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the runtime flow and module
ownership. The root AgentRuntime is the only writer. Subagents receive a
read-only ToolRegistry and are limited to three concurrent workers.

## Verification

```powershell
uv run ruff format --check .
uv run ruff check .
uv run mypy src
uv run pytest --cov=minicode_py --cov-report=term-missing
uv build
uv run pip-audit
```

The repository currently contains 20 fixed Coding Agent task definitions and 50
FTS5 Memory cases. See [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Fixed fixtures
validate the harness and retrieval pipeline; a real pass@k claim requires running
the tasks with a configured provider and preserving the result JSON.

### Measured status

**This section deliberately quotes no absolute counts.** Test and coverage numbers
change with every commit, and they differ between Windows and Linux because the
suite branches on `sys.platform`. Treat the commands above as the only authority
and re-run them rather than quoting a figure from a document.

Last verified: 2026-12-12, locally on Windows (Python 3.12) and in CI on both
matrix legs. The relationships below held at that point; re-confirm before relying
on them.

What holds as a relationship, rather than a number:

- **Tests: all pass.** The suite is green on both platforms in the CI matrix
  (`windows-latest`, `ubuntu-latest`). On Windows exactly one case is skipped —
  the symlink-escape test, which needs an account allowed to create symbolic
  links. On Linux that case runs, so the collected count legitimately differs by
  one between the two platforms. A skip here means "this OS cannot exercise it",
  not "this failed".
- **Coverage: the gate is met.** `tool.coverage.report.fail_under = 86` in
  `pyproject.toml`, and `--cov` runs as part of `addopts`, so a regression below
  the gate fails the suite instead of passing silently.
- **What the gate does *not* cover:** the Tk desktop client (`desktop.py`) is
  listed in `tool.coverage.run.omit`. The desktop layer has no tests and is a
  known open gap. Any coverage figure this project reports is the omitting scope,
  never whole-repository coverage — do not conflate the two.
- **Dependency audit:** `uv run pip-audit` reports 70 advisories across 8
  transitive dependencies. This baseline is pinned by resolved versions in
  `uv.lock`, so it moves only when dependencies move. The detail table is in
  [docs/SECURITY.md](docs/SECURITY.md).

## Security and scope

See [docs/SECURITY.md](docs/SECURITY.md). MiniCode-Py never stores provider keys,
requires approval for mutating actions, rejects workspace escapes and dangerous
commands, labels tool output as untrusted data, and validates MCP environment
values as `${ENV_VAR}` references.

Version 1.0 intentionally excludes worktree-writing agents, nested agents, IDE
plugins, remote sessions, and a Skill marketplace. GitHub creation/push and PyPI
publishing are separate, user-approved external operations.

## Attribution

The design is informed by public architecture discussions and behavior of the
[JiayuXu0/MiniCode (MIT)](https://github.com/JiayuXu0/MiniCode) and
[NousResearch/hermes-agent](https://github.com/NousResearch/hermes-agent).
MiniCode-Py does not copy source code from those projects or from unlicensed
Python ports. This project is released under the MIT License; see [LICENSE](LICENSE).
