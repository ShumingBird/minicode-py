# MiniCode-Py Frozen Implementation Spec

MiniCode-Py is an independent Python 3.12 coding-agent runtime. It implements a typed
agent loop, tool calling, workspace permissions, append-only sessions, context
compaction, layered memory, prompt-cache accounting, skills, MCP integration,
read-only subagents, a Rich CLI, and a Textual TUI.

The runtime is inspired by public architectural patterns in Claude Code, the MIT
MiniCode reference implementation, and Nous Research's MIT Hermes Agent. No source
code is copied from unlicensed Python ports.

## Required proof

```powershell
uv run ruff check .
uv run mypy src
uv run pytest --cov=minicode_py --cov-report=term-missing
uv build
```

## Measured status

**This block carries no absolute counts on purpose.** Test and coverage numbers
move with every commit and differ between Windows and Linux, so the commands above
stay the only authority.

Last verified: 2026-12-12, locally on Windows (Python 3.12) and in CI on both
matrix legs.

- **Tests: all pass** on both platforms. On Windows one case is skipped — the
  symlink-escape test, which needs an account permitted to create symbolic links.
  It runs on Linux, so a one-off collected-count difference across platforms is
  expected rather than a failure.
- **Coverage: the gate `fail_under = 86` is met**, and `--cov` sits in `addopts`
  so the `pytest --cov` step above fails the build if coverage regresses.
- The configured scope omits `desktop.py` via `tool.coverage.run.omit`. The Tk
  desktop layer is untested and is an open gap; no reported coverage figure counts
  it, so never restate one as whole-repository coverage.
- Dependency audit: `uv run pip-audit` reports 70 advisories across 8 transitive
  dependencies, pinned by `uv.lock`; see [docs/SECURITY.md](docs/SECURITY.md).
- The commands above are authoritative. If the gate definition changes, update
  this block in the same change.

## Boundaries

- Python 3.12, Windows and Linux.
- OpenAI-compatible provider first, with DeepSeek as the live smoke-test target.
- At most three read-only subagents; all mutations stay with the root agent.
- No worktree writers, IDE integration, remote sessions, or skill marketplace in 1.0.
- Secrets are read from environment variables and never persisted.

