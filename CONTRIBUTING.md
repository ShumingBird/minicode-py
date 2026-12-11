# Contributing

Use Python 3.12 and `uv`. Keep generated state under the project directory and do
not commit `.venv`, API keys, pytest temp files, or model transcripts containing
private source.

Before opening a change:

```powershell
uv sync --all-extras
uv run ruff format .
uv run ruff check .
uv run mypy src
uv run pytest --cov=minicode_py --cov-report=term-missing
uv build
```

New behavior should have a focused failing test first, then the smallest
implementation that turns it green. Keep all writes in the root Agent tools and
preserve the read-only subagent boundary. Do not add LangGraph or copy source from
reference agents.

## Current measured status

**Do not add absolute counts to this section.** They go stale on every commit and
they legitimately differ between Windows and Linux. State the relationship and the
gate; let the commands be the authority.

Last verified: 2026-12-12, locally on Windows (Python 3.12) and in CI on both
matrix legs.

- **Tests: all pass.** Green on both platforms. On Windows one case is skipped
  (the symlink-escape test needs an account that can create symbolic links); on
  Linux it runs. A differing collected count between platforms is expected, not a
  failure.
- **Coverage: the gate is met.** `fail_under = 86` in `pyproject.toml`, with
  `--cov` in `addopts` so a drop below the gate fails the suite rather than
  passing quietly. Keep it that way.
- **Scope caveat:** `desktop.py` is omitted via `tool.coverage.run.omit` and has
  no tests. That is a known gap, not a finished area. Any figure this project
  reports is the omitting scope — never restate it as whole-repository coverage.
- **Dependency audit:** `uv run pip-audit` reports 70 advisories across 8
  transitive dependencies, pinned by `uv.lock`. See
  [docs/SECURITY.md](docs/SECURITY.md) for the baseline. Do not describe the audit
  as clean.
