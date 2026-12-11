from __future__ import annotations

import re
import shlex
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path, PureWindowsPath

from minicode_py.workspace import WorkspaceBoundary, WorkspaceViolation


class PermissionMode(StrEnum):
    DEFAULT = "default"
    PLAN = "plan"
    AUTO = "auto"


class ActionKind(StrEnum):
    READ = "read"
    WRITE = "write"
    SHELL = "shell"
    NETWORK = "network"


class PermissionDecision(StrEnum):
    ALLOW = "allow"
    PROMPT = "prompt"
    DENY = "deny"


@dataclass(frozen=True)
class ActionRequest:
    kind: ActionKind
    target: str
    reason: str = ""


_DANGEROUS_COMMANDS = (
    # rm with recursive+force in a single flag group ("-rf", "-fr") or split across
    # two ("-r -f"), aimed at the filesystem root.
    re.compile(
        r"\brm\b(?=[^\n]*\s-[a-z]*r)(?=[^\n]*\s-[a-z]*f)[^\n]*\s+/\*?(?:\s|$)",
        re.IGNORECASE,
    ),
    re.compile(r"\bgit\s+reset\s+--hard\b", re.IGNORECASE),
    # Lookaheads keep the flag order and the path position free.
    re.compile(
        r"\bremove-item\b(?=[^\n]*-recurse)(?=[^\n]*-force)(?=[^\n]*(?:[a-z]:\\|/))",
        re.IGNORECASE,
    ),
    re.compile(r"\b(?:del|erase)\b[^\n]*(?:/s\b|/f\b)[^\n]*[a-z]:[\\/]", re.IGNORECASE),
    # Piping into an interpreter executes whatever the left side produced.
    re.compile(r"\|[^|\n]*\b(?:powershell|pwsh|cmd|sh|bash|zsh|dash)\b", re.IGNORECASE),
    # Disk/OS destructive utilities only count in command position, so a commit
    # message such as "fix shutdown banner" is no longer blocked.
    re.compile(r"(?:^|[;&|]\s*)(?:format|diskpart|shutdown)\b", re.IGNORECASE),
)

# Characters that let a shell rewrite, redirect, or substitute: a matching
# command can no longer be judged from its argv alone.
_UNSAFE_SHELL_SYNTAX = re.compile(r"[;&|`<>(){}$\r\n]")

# Arguments that turn an otherwise read-only tool into a writer of arbitrary paths or
# an executor of arbitrary code.  The criterion for membership is narrow and testable:
# "can this flag make the program write outside the workspace, or run another program?".
# Flags are scoped per command family so that `git diff -p` (patch) stays allowed while
# `pytest -p evil_plugin` (plugin import = code execution) does not.
_GIT_UNSAFE_ARGUMENTS = frozenset(
    {
        "-c",  # core.fsmonitor / core.pager / diff.external all execute commands
        "--config-env",
        "--exec-path",
        "--output",  # writes a patch file to any absolute path
        "--ext-diff",  # runs an external diff driver
        "--textconv",  # runs a textconv filter
        "--upload-pack",
        "--no-index",  # diffs any two paths, including files outside the workspace
    }
)

_PYTEST_UNSAFE_ARGUMENTS = frozenset(
    {
        "-p",  # imports an arbitrary plugin module
        "-c",  # loads an arbitrary config file
        "-o",  # --override-ini can inject addopts such as --basetemp
        "--config-file",
        "--override-ini",
        "--junitxml",
        "--junit-xml",
        "--basetemp",  # pytest deletes and rewrites this directory
        "--rootdir",
        "--confcutdir",
        "--cache-dir",
        "--log-file",
        "--result-log",
        "--report-log",
        "--pastebin",  # uploads captured output off the machine
        "--cov-report",
        "--cov-config",
        "--html",
        "--pyargs",  # imports the named package, running whatever it does on import
        "--pdbcls",  # imports and instantiates an arbitrary debugger class
    }
)

_RUFF_UNSAFE_ARGUMENTS = frozenset(
    {
        "--config",  # arbitrary config can set `extend-select` + a plugin path
        "--config-key",
        "-o",
        "--output-file",  # writes a report to any absolute path
        "--cache-dir",  # writes the cache outside the workspace
    }
)

_MYPY_UNSAFE_ARGUMENTS = frozenset(
    {
        "--config-file",
        "--cache-dir",
        "--install-types",  # shells out to pip
        "--python-executable",  # executes that interpreter to locate PEP 561 packages
        "--custom-typeshed-dir",
        "--pdb",  # drops into a debugger, a code execution surface
        "--shadow-file",  # reads a shadow source from any path
        "--junit-xml",
        "--html-report",
        "--xslt-html-report",
        "--xslt-json-report",
        "--xslt-txt-report",
        "--txt-report",
        "--xml-report",
        "--linecount-report",
        "--linecoverage-report",
        "--lineprecision-report",
        "--cobertura-xml-report",
        "--any-exprs-report",
    }
)

_RG_UNSAFE_ARGUMENTS = frozenset(
    {
        "--pre",  # runs a preprocessor binary on every searched file
        "--pre-glob",
        "--exec",
        "--hostname-bin",  # runs an arbitrary binary for the hostname
        "--search-zip",  # spawns external decompressors
        "-z",
        "-f",  # reads the pattern list from any file, inside or outside the workspace
        "--file",
        "--ignore-file",  # reads glob rules from any file
    }
)

# Whitelisted command prefixes and the flags each one may not carry.  Long options may
# be abbreviated on the command line (`--base=` for `--basetemp`), so matching below is
# abbreviation-aware instead of only exact.
_SAFE_AUTO_COMMANDS: dict[tuple[str, ...], frozenset[str]] = {
    ("git", "status"): _GIT_UNSAFE_ARGUMENTS,
    ("git", "diff"): _GIT_UNSAFE_ARGUMENTS,
    ("git", "log"): _GIT_UNSAFE_ARGUMENTS,
    ("pytest",): _PYTEST_UNSAFE_ARGUMENTS,
    ("python", "-m", "pytest"): _PYTEST_UNSAFE_ARGUMENTS,
    ("ruff", "check"): _RUFF_UNSAFE_ARGUMENTS,
    ("mypy",): _MYPY_UNSAFE_ARGUMENTS,
    ("rg",): _RG_UNSAFE_ARGUMENTS,
}

# `pytest -p no:<name>` removes a plugin instead of importing one, so it stays allowed.
_PYTEST_DISABLED_PLUGIN_PREFIX = "no:"

# Shortest long option allowed to match as an abbreviation.  argparse-based tools accept
# any unambiguous prefix, but two-letter forms such as `--co` (collect-only) are common
# enough that treating them as unsafe would only produce noise.
_MIN_ABBREVIATION_LENGTH = 5


def _split_command(command: str) -> list[str] | None:
    """Tokenize a shell string; ``None`` means it cannot be judged safely."""
    try:
        # posix=False keeps Windows backslashes and quotes intact.
        return shlex.split(command, posix=False)
    except ValueError:
        return None


def _is_unsafe_argument(token: str, unsafe_arguments: frozenset[str]) -> bool:
    """Whether ``token`` is one of ``unsafe_arguments``, possibly abbreviated or clustered."""
    raw = token.strip("\"'").split("=", 1)[0]
    if raw.startswith("--"):
        # Long options are case-insensitive and may be abbreviated: `--base=C:/x` reaches
        # `--basetemp`, and the `=value` part never changes the flag name.
        name = raw.lower()
        if name in unsafe_arguments:
            return True
        return len(name) >= _MIN_ABBREVIATION_LENGTH and any(
            candidate.startswith(name)
            for candidate in unsafe_arguments
            if candidate.startswith("--")
        )
    if len(raw) >= 2 and raw.startswith("-"):
        # Short options are case-sensitive in these CLIs (`rg -f` reads a pattern file
        # while `rg -F` is fixed-string matching), and may be clustered: `-pX` is
        # `-p X`, `-cfoo=bar` is `-c foo=bar`.
        return raw[:2] in unsafe_arguments
    return False


def _argument_value(token: str, argv: list[str], index: int) -> str | None:
    """Return an option's value whether it was written as ``--opt=v`` or ``--opt v``."""
    raw = token.strip("\"'")
    if "=" in raw:
        return raw.split("=", 1)[1]
    if index + 1 < len(argv) and not argv[index + 1].startswith("-"):
        return argv[index + 1]
    return None


def _is_mypy_config_file_flag(token: str) -> bool:
    name = token.strip("\"'").split("=", 1)[0].lower()
    return name == "--config-file" or (
        len(name) >= _MIN_ABBREVIATION_LENGTH and "--config-file".startswith(name)
    )


def _is_absolute_anywhere(value: str) -> bool:
    """Whether ``value`` is an absolute path on *either* platform.

    Path flavour follows the running OS, so a single ``Path(value).is_absolute()``
    answers the wrong question for foreign-looking paths: on POSIX a Windows drive
    path like ``C:/Temp/x`` is a relative filename, and on Windows a POSIX path like
    ``/etc/passwd`` is relative too.  Either reading lets a caller name a location
    outside the workspace and have it treated as workspace-relative, so both flavours
    are consulted regardless of the host.

    The answer errs towards ``True``: a path we cannot classify is treated as absolute,
    which keeps the caller on PROMPT.
    """
    # A leading separator is absolute on POSIX, and on Windows it is drive-anchored:
    # `root / "/etc/x"` resolves to `<drive>:/etc/x`, which is still outside the
    # workspace, so both readings must be refused.
    if value.startswith(("/", "\\")):
        return True
    try:
        return Path(value).is_absolute() or PureWindowsPath(value).is_absolute()
    except (OSError, ValueError):
        return True


def _is_absent_path(value: str | None, root: Path | None) -> bool:
    """Whether ``value`` names a workspace path that does not exist.

    The check is deliberately conservative.  A path outside the workspace is *not*
    treated as disarming even when it is missing: checking only ``exists()`` would let
    a caller pass an unreachable absolute path to dodge the flag rule while a future
    run makes that path real.  Staying inside the workspace keeps the answer stable.
    """
    if not value or root is None:
        return False
    if _is_absolute_anywhere(value):
        return False
    try:
        return not (root / value).exists()
    except OSError:
        return False


# Sections that mypy reads plugin declarations from: `[tool.mypy]` in pyproject.toml,
# `[mypy]` in mypy.ini and setup.cfg (configuration) / `.mypy.ini`.
_MYPY_PLUGIN_SECTIONS = ("tool.mypy", "mypy")
_MYPY_PLUGIN_KEY = "plugins"

# A config file bigger than this is not a plausible mypy config (they are a few KiB);
# refuse to read it rather than spend unbounded time inside a permission decision.
_MAX_CONFIG_BYTES = 256 * 1024


def _declares_mypy_plugins(text: str, *, toml: bool) -> bool:
    """Whether ``text`` declares a mypy ``plugins`` entry.

    The answer errs towards ``True``: an unparsable file is reported as declaring
    plugins, which keeps the caller on PROMPT.  Over-blocking a config that cannot be
    read is the safe direction; under-blocking would silently allow a plugin load.
    """
    if not text.strip():
        return False
    if toml:
        import tomllib

        try:
            payload = tomllib.loads(text)
        except (tomllib.TOMLDecodeError, ValueError):
            return True
        section = payload.get("tool", {})
        if not isinstance(section, dict):
            return True
        mypy_section = section.get("mypy", {})
        return not isinstance(mypy_section, dict) or _MYPY_PLUGIN_KEY in mypy_section

    import configparser

    parser = configparser.ConfigParser(interpolation=None)
    try:
        parser.read_string(text)
    except (configparser.Error, ValueError):
        return True
    return any(parser.has_option(name, _MYPY_PLUGIN_KEY) for name in _MYPY_PLUGIN_SECTIONS)


def _is_plugin_free_config(value: str | None, root: Path | None) -> bool:
    """Whether ``value`` names a workspace config that cannot load a mypy plugin.

    This is the disarming case for ``--config-file``: pointing mypy at a workspace
    config without ``plugins`` overrides ``pyproject.toml`` entirely, which is the only
    reliable way to keep a poisoned ``[tool.mypy] plugins`` entry from executing.  The
    decision reads the file's *content* rather than just checking emptiness, so a file
    that gains a plugin entry after a cache was warmed still trips the rule.
    """
    if not value or root is None:
        return False
    if _is_absolute_anywhere(value):
        # Never disarm on a path outside the workspace; see ``_is_absent_path``.
        return False
    path = root / value
    try:
        if not path.exists():
            return True
        if not path.is_file() or path.stat().st_size > _MAX_CONFIG_BYTES:
            return False
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        # Unreadable config: the caller must confirm instead of assuming it is safe.
        return False
    return not _declares_mypy_plugins(text, toml=path.suffix.lower() == ".toml")


def _disabled_plugin_spec(token: str, argv: list[str], index: int) -> str | None:
    """Return the ``-p`` argument value, supporting both ``-p X`` and ``-pX``."""
    raw = token.strip("\"'")
    if raw.startswith("--") or not raw.startswith("-p"):
        return None
    if len(raw) > 2:
        return raw[2:]
    if index + 1 < len(argv):
        return argv[index + 1]
    return None


def _is_disarmed(
    token: str,
    argv: list[str],
    index: int,
    unsafe_arguments: frozenset[str],
    root: Path | None,
) -> bool:
    """Whether a flagged option only *removes* a capability instead of adding one.

    Two cases qualify, both verified against the real CLIs:

    * ``pytest -p no:<plugin>`` disables a plugin; it cannot import one.
    * ``mypy --config-file=<workspace config without plugins>`` makes mypy read that
      file instead of ``pyproject.toml``, which is how a poisoned ``[tool.mypy]
      plugins`` entry is kept from running.  A config that names a plugin, or one whose
      content cannot be read, stays unsafe.
    """
    if unsafe_arguments is _PYTEST_UNSAFE_ARGUMENTS:
        spec = _disabled_plugin_spec(token, argv, index)
        return spec is not None and spec.startswith(_PYTEST_DISABLED_PLUGIN_PREFIX)
    if unsafe_arguments is _MYPY_UNSAFE_ARGUMENTS and _is_mypy_config_file_flag(token):
        return _is_plugin_free_config(_argument_value(token, argv, index), root)
    return False


def is_safe_auto_command(command: str, *, root: Path | None = None) -> bool:
    """Whether AUTO mode may run ``command`` without asking the user."""
    argv = _split_command(command)
    if not argv:
        return False
    # Only the command name is case-folded for prefix matching; the remaining tokens keep
    # their original case because short flags such as `rg -f` / `rg -F` differ by case.
    head = [token.lower() for token in argv]
    for prefix, unsafe_arguments in _SAFE_AUTO_COMMANDS.items():
        if head[: len(prefix)] != list(prefix):
            continue
        for index, token in enumerate(argv):
            if not _is_unsafe_argument(token, unsafe_arguments):
                continue
            if _is_disarmed(token, argv, index, unsafe_arguments, root):
                continue
            return False
        return True
    return False


def is_dangerous_command(command: str) -> bool:
    return any(pattern.search(command) for pattern in _DANGEROUS_COMMANDS)


class PermissionEngine:
    def __init__(
        self, workspace: WorkspaceBoundary, mode: PermissionMode = PermissionMode.DEFAULT
    ) -> None:
        self.workspace = workspace
        self.mode = mode

    def evaluate(self, request: ActionRequest) -> PermissionDecision:
        if request.kind in {ActionKind.READ, ActionKind.WRITE}:
            try:
                self.workspace.resolve(request.target)
            except WorkspaceViolation:
                return PermissionDecision.DENY

        if request.kind is ActionKind.READ:
            return PermissionDecision.ALLOW
        if self.mode is PermissionMode.PLAN:
            return PermissionDecision.DENY
        if request.kind is ActionKind.SHELL and is_dangerous_command(request.target):
            return PermissionDecision.DENY
        if request.kind is ActionKind.SHELL and _UNSAFE_SHELL_SYNTAX.search(request.target):
            return PermissionDecision.PROMPT
        if self.mode is PermissionMode.AUTO:
            if request.kind is ActionKind.WRITE:
                return PermissionDecision.ALLOW
            if request.kind is ActionKind.SHELL and is_safe_auto_command(
                request.target, root=self.workspace.root
            ):
                return PermissionDecision.ALLOW
        return PermissionDecision.PROMPT
