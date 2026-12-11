"""Smoke tests for the ``python -m minicode_py`` entry point.

``__main__.py`` is a four-line shim whose body only runs when the module is
executed as ``__main__``. Two complementary tests cover it:

* ``test_module_entrypoint_*`` spawn a real interpreter. This is the form users
  actually invoke, so it is the one worth asserting on, but coverage cannot
  attribute a subprocess back to the parent run.
* ``test_main_guard_*`` run the module in-process through ``runpy``. That is what
  gives ``__main__.py`` its statement and branch coverage: one call with
  ``run_name="__main__"`` (the guard is true) and one with the default run name
  (the guard is false and importing the shim must stay inert).
"""

from __future__ import annotations

import runpy
import subprocess
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).parents[1]


def run_module(*args: str) -> subprocess.CompletedProcess[str]:
    """Run ``python -m minicode_py`` with the given arguments."""
    # S603: the argv is built here from sys.executable and literal flags, never
    # from test data. shell=True is never used.
    return subprocess.run(  # noqa: S603
        [sys.executable, "-m", "minicode_py", *args],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=120,
        check=False,
    )


def test_module_entrypoint_prints_help_and_exits_zero() -> None:
    result = run_module("--help")

    assert result.returncode == 0, result.stderr
    assert "Usage:" in result.stdout
    assert "minicode_py" in result.stdout
    assert "Commands" in result.stdout


def test_module_entrypoint_exits_two_when_command_is_missing() -> None:
    result = run_module()

    assert result.returncode == 2
    assert "Usage:" in result.stdout


def test_main_guard_executes_the_cli_app(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """The ``if __name__ == "__main__"`` branch hands control to the Typer app."""
    monkeypatch.setattr(sys, "argv", ["minicode-py", "--help"])

    with pytest.raises(SystemExit) as exit_info:
        runpy.run_module("minicode_py.__main__", run_name="__main__", alter_sys=False)

    captured = capsys.readouterr()
    assert exit_info.value.code == 0
    assert "Usage:" in captured.out
    assert captured.err == ""


def test_main_guard_stays_inert_when_module_is_only_imported(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Importing the shim must not run the CLI: the guard is false."""
    monkeypatch.setattr(sys, "argv", ["minicode-py", "--help"])

    runpy.run_module("minicode_py.__main__", run_name="minicode_py.__main__")

    captured = capsys.readouterr()
    assert "Usage:" not in captured.out
