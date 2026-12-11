"""Shared pytest fixtures.

``data_home()`` falls back to the platform data directory (on Windows
``%LOCALAPPDATA%\\minicode-py``) whenever ``MINICODE_HOME`` is unset. Tests that
reach ``_project_paths()``, ``SessionStore``, ``MemoryStore`` or
``SkillProposalStore`` without an override therefore read and write the real user
profile and leave state behind between runs.

The ``autouse`` fixture below points ``MINICODE_HOME`` at a per-test directory so
every test owns a private state tree, then asserts the redirect actually took
effect. Tests that need a specific layout still win: they run after the fixture
and can call ``monkeypatch.setenv`` themselves.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from minicode_py.paths import data_home


@pytest.fixture(autouse=True)
def isolated_minicode_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Give every test a private ``MINICODE_HOME`` under its own ``tmp_path``."""
    home = tmp_path / ".minicode-home"
    monkeypatch.setenv("MINICODE_HOME", str(home))

    resolved = data_home()
    if not resolved.is_relative_to(tmp_path):
        raise AssertionError(f"MINICODE_HOME did not isolate data_home(): {resolved}")

    return home
