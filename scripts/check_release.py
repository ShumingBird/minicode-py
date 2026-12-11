#!/usr/bin/env python
"""Assert the built wheel actually contains what the project promises.

The 2026-08-10 wheel in ``dist/`` shipped without ``credentials.py``,
``desktop.py``, ``py.typed`` or the ``minicode-py-desktop`` console script, and no
check in CI noticed. This script is that missing check, so a rotting artifact
fails loudly instead of reaching a user.

Usage:
    python scripts/check_release.py                 # check dist/*.whl
    python scripts/check_release.py path/to.whl     # check one specific wheel

Exit code 0 means the wheel is complete; 1 means it is not, and every missing
item is printed.
"""

from __future__ import annotations

import sys
import zipfile
from pathlib import Path

# Modules that must ship: the runtime surface plus the two optional entry points.
REQUIRED_MODULES = (
    "minicode_py/__init__.py",
    "minicode_py/__main__.py",
    "minicode_py/background.py",
    "minicode_py/benchmarks.py",
    "minicode_py/cli.py",
    "minicode_py/config.py",
    "minicode_py/context.py",
    "minicode_py/credentials.py",
    "minicode_py/desktop.py",
    "minicode_py/mcp_client.py",
    "minicode_py/memory.py",
    "minicode_py/models.py",
    "minicode_py/paths.py",
    "minicode_py/permissions.py",
    "minicode_py/providers/__init__.py",
    "minicode_py/providers/base.py",
    "minicode_py/providers/mock.py",
    "minicode_py/providers/openai_compatible.py",
    "minicode_py/runtime.py",
    "minicode_py/sessions.py",
    "minicode_py/skills.py",
    "minicode_py/subagents.py",
    "minicode_py/tools/__init__.py",
    "minicode_py/tools/base.py",
    "minicode_py/tools/extensions.py",
    "minicode_py/tools/files.py",
    "minicode_py/tools/shell.py",
    "minicode_py/tools/tasks.py",
    "minicode_py/tui/__init__.py",
    "minicode_py/tui/app.py",
    "minicode_py/workspace.py",
)

# PEP 561 marker: without it, type checkers ignore the installed package.
REQUIRED_MARKERS = ("minicode_py/py.typed",)

# Console scripts that must be declared in the wheel metadata.
REQUIRED_SCRIPTS = ("minicode-py", "minicode-py-desktop")


def _find_entry_points(names: list[str]) -> str | None:
    for name in names:
        if name.endswith(".dist-info/entry_points.txt"):
            return name
    return None


def check_wheel(wheel: Path) -> list[str]:
    """Return a list of problems; an empty list means the wheel is complete."""
    problems: list[str] = []

    try:
        archive = zipfile.ZipFile(wheel)
    except zipfile.BadZipFile as exc:
        return [f"{wheel.name}: not a readable zip archive ({exc})"]

    with archive:
        names = archive.namelist()
        bad = archive.testzip()
        if bad is not None:
            problems.append(f"{wheel.name}: corrupt member {bad}")

        for module in REQUIRED_MODULES:
            if module not in names:
                problems.append(f"{wheel.name}: missing module {module}")

        for marker in REQUIRED_MARKERS:
            if marker not in names:
                problems.append(f"{wheel.name}: missing {marker} (package is not typed)")

        entry_points_name = _find_entry_points(names)
        if entry_points_name is None:
            problems.append(f"{wheel.name}: missing .dist-info/entry_points.txt")
        else:
            entry_points = archive.read(entry_points_name).decode("utf-8")
            for script in REQUIRED_SCRIPTS:
                if f"{script} =" not in entry_points:
                    problems.append(f"{wheel.name}: entry_points.txt lacks {script}")

    return problems


def main(argv: list[str]) -> int:
    if len(argv) > 1:
        wheels = [Path(argv[1])]
    else:
        dist = Path(__file__).resolve().parents[1] / "dist"
        wheels = sorted(dist.glob("*.whl"))

    if not wheels:
        print("check_release: no wheel found in dist/ — run `uv build` first")
        return 1

    problems: list[str] = []
    for wheel in wheels:
        if not wheel.is_file():
            print(f"check_release: {wheel} does not exist")
            return 1
        problems.extend(check_wheel(wheel))

    if problems:
        print(f"check_release: FAILED ({len(problems)} problem(s))")
        for problem in problems:
            print(f"  - {problem}")
        return 1

    for wheel in wheels:
        print(f"check_release: OK {wheel.name}")
    print(
        f"check_release: {len(wheels)} wheel(s) contain "
        f"{len(REQUIRED_MODULES)} modules, {len(REQUIRED_MARKERS)} marker(s), "
        f"{len(REQUIRED_SCRIPTS)} console scripts"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
