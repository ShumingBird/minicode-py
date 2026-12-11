from __future__ import annotations

import hashlib
import os
from pathlib import Path

from platformdirs import user_data_path


def data_home() -> Path:
    override = os.getenv("MINICODE_HOME")
    if override:
        return Path(override).expanduser().resolve()
    return Path(user_data_path("minicode-py", appauthor=False))


def workspace_data_dir(workspace: Path) -> Path:
    resolved = workspace.resolve()
    digest = hashlib.sha256(str(resolved).casefold().encode("utf-8")).hexdigest()[:16]
    return data_home() / "projects" / digest
