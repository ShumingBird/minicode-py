from __future__ import annotations

import asyncio
from contextlib import suppress
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

from pydantic import BaseModel, Field


class BackgroundTaskStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class BackgroundTask(BaseModel):
    id: str
    command: str
    cwd: Path
    status: BackgroundTaskStatus = BackgroundTaskStatus.RUNNING
    output: str = ""
    exit_code: int | None = None
    metadata: dict[str, object] = Field(default_factory=dict)


class BackgroundTaskManager:
    def __init__(self) -> None:
        self._records: dict[str, BackgroundTask] = {}
        self._processes: dict[str, asyncio.subprocess.Process] = {}
        self._monitors: dict[str, asyncio.Task[BackgroundTask]] = {}

    async def start(self, command: str, *, cwd: Path) -> str:
        process = await asyncio.create_subprocess_shell(
            command,
            cwd=cwd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        task_id = str(uuid4())
        record = BackgroundTask(id=task_id, command=command, cwd=cwd)
        self._records[task_id] = record
        self._processes[task_id] = process
        self._monitors[task_id] = asyncio.create_task(self._collect(task_id))
        return task_id

    async def wait(self, task_id: str) -> BackgroundTask:
        try:
            return await self._monitors[task_id]
        except KeyError as exc:
            raise KeyError(f"Unknown background task: {task_id}") from exc

    def get(self, task_id: str) -> BackgroundTask:
        try:
            return self._records[task_id].model_copy(deep=True)
        except KeyError as exc:
            raise KeyError(f"Unknown background task: {task_id}") from exc

    def list_tasks(self) -> list[BackgroundTask]:
        return [record.model_copy(deep=True) for record in self._records.values()]

    async def stop(self, task_id: str) -> None:
        try:
            process = self._processes[task_id]
            monitor = self._monitors[task_id]
        except KeyError as exc:
            raise KeyError(f"Unknown background task: {task_id}") from exc
        if process.returncode is None:
            process.kill()
            await process.wait()
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor
        record = self._records[task_id]
        record.status = BackgroundTaskStatus.CANCELLED
        record.exit_code = process.returncode

    async def _collect(self, task_id: str) -> BackgroundTask:
        process = self._processes[task_id]
        stdout, stderr = await process.communicate()
        output = stdout.decode(errors="replace")
        error_output = stderr.decode(errors="replace")
        record = self._records[task_id]
        record.output = output + (("\n" if output and error_output else "") + error_output)
        record.exit_code = process.returncode
        record.status = (
            BackgroundTaskStatus.COMPLETED
            if process.returncode == 0
            else BackgroundTaskStatus.FAILED
        )
        return record.model_copy(deep=True)
