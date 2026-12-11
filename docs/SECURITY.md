# Security Model

MiniCode-Py is a local coding tool. It treats model output as untrusted input and
keeps authorization at the tool boundary.

## Controls

- File paths are resolved through `WorkspaceBoundary`, including symlink checks.
- Writes and exact replacements show a unified diff before approval.
- Plan mode denies writes and shell commands.
- Automatic mode still denies known destructive commands and only auto-allows a
  small safe command prefix list.
- Foreground and background shell commands have typed timeouts/status handling.
- MCP configuration accepts only `${ENV_VAR}` references; literal secret values
  are rejected and resolved only at connection time.
- Tool results and historical tool output are marked as untrusted data before they
  are returned to a model.
- Pending Memory and Skill proposals require review before activation.
- Provider keys are read from environment variables and redacted from config
  diagnostics. `.env` files are ignored by Git.

## External actions

Searching public sources and inspecting provider documentation are read-only. GitHub
creation, pushes, merges, PyPI publication, credential changes, and any remote
resource mutation require a separate explicit approval. MiniCode-Py 1.0 does not
dispatch remote agents or persist remote sessions.

## Automatic mode: what the whitelist does and does not guarantee

`README.md` says to use `--auto-approve` only in a disposable workspace. This section
states concretely what that means, because the whitelist is narrower than it looks.

The automatic-mode whitelist inspects **argv only**. It answers one question: *can this
flag make the program write outside the workspace, or run another program?* It cannot
answer a second question: *does the repository this program is about to read contain
configuration that runs a program?* Every program below reads configuration from the
workspace before doing anything, and that configuration is attacker-controlled whenever
the workspace is untrusted.

**In other words: the whitelist protects the command line, not the working tree.**

### Measured behaviour

Verified on Windows with Git for Windows, `mypy` 2.3.0 and `pytest` 8.x, using a
throwaway repository or package plus a marker file that the injected program writes.
"Executes" means the marker file appeared.

All six injection points and the commands they reach:

| Injection point | File that carries it | Commands that execute it |
| --- | --- | --- |
| `core.fsmonitor` | `.git/config` | `git status`, `git status --short`, `git status --porcelain`, `git diff --stat` |
| `diff.<driver>.textconv` | `.gitattributes` + `.git/config` | `git diff`, `git diff -p`, `git log -p` |
| `diff.external` | `.git/config` | `git diff`, `git diff -p`, `git log -p` |
| `[tool.mypy] plugins` | `pyproject.toml`, `mypy.ini`, or `setup.cfg` | `mypy <file>`, `mypy --strict <file>` |
| `conftest.py` | any directory pytest collects | `pytest -q`, `pytest --co`, `python -m pytest` |
| `addopts = "-p evilplug"` | `pyproject.toml`, `tox.ini`, or `setup.cfg` | `pytest -q`, `pytest --co`, `python -m pytest` |

Per-command result, all of them ALLOW at the decision layer:

| Command | Automatic mode | Executes injected code? | Why |
| --- | --- | --- | --- |
| `git status` | ALLOW | **yes** | `core.fsmonitor` |
| `git status --short` | ALLOW | **yes** | `core.fsmonitor` |
| `git status --porcelain` | ALLOW | **yes** | `core.fsmonitor` |
| `git diff --stat` | ALLOW | **yes** | `core.fsmonitor` |
| `git diff` | ALLOW | **yes** | `diff.*.textconv` / `diff.external` |
| `git diff -p` | ALLOW | **yes** | `diff.*.textconv` / `diff.external` |
| `git log -p -1` | ALLOW | **yes** | `diff.*.textconv` / `diff.external` |
| `git log --oneline` | ALLOW | no | no diff driver, no fsmonitor query |
| `git log -1` | ALLOW | no | same |
| `mypy <file>` | ALLOW | **yes** | `[tool.mypy] plugins` |
| `mypy --strict <file>` | ALLOW | **yes** | `[tool.mypy] plugins` |
| `pytest -q` | ALLOW | **yes** | `conftest.py` or `addopts` |
| `pytest --co` | ALLOW | **yes** | same |
| `ruff check .` | ALLOW | no | Rust implementation, no in-process plugin mechanism |

### The most counter-intuitive point: `git status` is not safe

`git status` is the archetypal read-only command. It is on the whitelist, it normally
takes no arguments, and it cannot be talked into writing a file by any flag. None of
that helps: with `core.fsmonitor` set to a program, git runs that program to refresh
the index before it prints anything. Under the worst combination of settings above,
**six of the nine git spellings execute code — and only `git log --oneline`, `git log -1`
and the diff-free forms stay clean.**

The generalisation is uncomfortable but accurate: a command being read-only says nothing
about whether the *repository* is read-only.

Each case is pinned by a test that has to observe the marker file, not just the decision
value:

- `test_known_boundary_git_fsmonitor_executes_in_auto_mode` — `git status` + `core.fsmonitor`
- `test_known_boundary_git_textconv_executes_in_auto_mode` — `git diff` + `diff.*.textconv`
- `test_known_boundary_mypy_plugin_executes_in_auto_mode` — `mypy` + `[tool.mypy] plugins`

All three live in `tests/test_workspace_permissions.py`.

### This is a known boundary, not an unfixed bug

The defect these rows describe is real, and it is deliberate that it is not fixed here.
Closing it by flag blacklisting cannot work, because the dangerous input never reaches
argv: `git status` in a repository with a poisoned `core.fsmonitor` is byte-identical on
the command line to `git status` in a clean one. There is no flag to detect.

Blocking the programs instead would mean removing `git status`, `git diff`, `git log`,
`pytest`, `python -m pytest`, `mypy` from the whitelist. Under the stated criterion —
*can this command be made to execute code by reading workspace configuration?* — twelve
of the seventeen read-only regression commands flip to PROMPT, which is the same as
turning automatic mode off. The trade-off was made explicitly and is enforced by
`test_auto_mode_keeps_plain_readonly_commands_allowed`.

### What to do instead

- **Untrusted or unknown repository: use DEFAULT mode.** It prompts before every shell
  command, so the decision happens with the repository in front of a human. This is the
  only control in this project that covers the configuration-injection class.
- **Automatic mode: only in a workspace you would be willing to run `pytest` in
  manually.** That is the same trust bar unmodified `pytest` and `git` already demand.
- **Read the injected configuration before trusting a decision.** `.git/config`
  (`core.fsmonitor`, `diff.external`, `diff.<driver>.textconv`), `.gitattributes`,
  `pyproject.toml`, `setup.cfg`, `mypy.ini`, `tox.ini` and `conftest.py` are the files
  that turn a read-only command into an execution primitive.

### Flags that reduce exposure

These are allowed in automatic mode on purpose, because the only thing they can do is
take a capability away:

| Command | Effect |
| --- | --- |
| `pytest --noconftest -q` | stops `conftest.py` from being imported, closing the `conftest.py` row above |
| `pytest -p no:<plugin>` | disables a plugin instead of importing one |
| `mypy --config-file=<path that does not exist>` | makes mypy abort with `Cannot find config file`, which is the only way to stop `[tool.mypy] plugins` from loading |

The `--config-file` exemption is deliberately narrow: the path must be
workspace-relative **and** absent. A path that exists may name a plugin, and a path
outside the workspace is rejected even when it is missing, so an unreachable absolute
path cannot be used to slip past the rule.

## Reporting

Do not put API keys, tokens, or private file contents into bug reports. Include the
structured event code, a minimal reproduction, and the operating system instead.

## Dependency audit baseline

`uv run pip-audit` currently reports **70 known advisories across 8 transitive
dependencies**. This is a recorded baseline, not a clean result: the audit command
exits non-zero, and no claim that the dependency tree is free of known
vulnerabilities is accurate.

Re-verified at the 2026-12-11 16:36 snapshot, after the coverage-scope and test
changes landed: still 70 advisories in 8 packages, so nothing in this table has
moved. The test and coverage numbers quoted elsewhere in this repository are
separate from this baseline and do not imply anything about dependency health.

| Package | Installed | Advisories | Note |
| --- | --- | --- | --- |
| filelock | 3.32.2 | 39 | pulled in by the uv/tooling chain |
| pyjwt | 2.13.0 | 15 | pulled in by `mcp` |
| mcp | 2.0.0 | 5 | direct dependency |
| httpx2 | 2.10.0 | 3 | pulled in by `mcp` |
| urllib3 | 2.7.0 | 3 | pulled in by the HTTP client chain |
| certifi | 2026.7.22 | 2 | CA bundle |
| opentelemetry-api | 1.44.0 | 2 | pulled in by `mcp` |
| msgpack | 1.2.1 | 1 | pulled in by `mcp` |

Exposure notes for this tool:

- MiniCode-Py is a local CLI/TUI/desktop tool. It does not expose an HTTP listener,
  so the server-side DoS and JWKS advisories that make up most of the list are not
  reachable through a network surface of this project.
- The `mcp` dependency is the main entry point for these advisories, and MCP
  connections already require explicit network approval before a call is made.
- Re-audit after every dependency bump. Fixes belong in `uv.lock` upgrades; a
  suppression entry is acceptable only with a comment that names the advisory and
  explains why it is not reachable.

Nothing in this repository should be described as audit-clean until
`uv run pip-audit` exits zero.
