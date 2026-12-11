from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from enum import StrEnum
from uuid import uuid4

from minicode_py.tools.base import ToolRegistry

Worker = Callable[[str, ToolRegistry], Awaitable[str]]


class SubagentLimitError(RuntimeError):
    pass


class SubagentCancelledError(RuntimeError):
    """Raised by :meth:`SubagentManager.wait` when the worker was cancelled.

    ``asyncio.CancelledError`` inherits ``BaseException`` and is reserved for
    cancelling *the awaiting task*. Re-raising it from ``wait()`` made callers
    unable to tell "the subagent was cancelled" apart from "I am being
    cancelled", and it escaped every ``except Exception`` handler on the way out.
    Wrapping it in a normal exception keeps both meanings separable.
    """


class SubagentStatus(StrEnum):
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class SubagentManager:
    def __init__(
        self,
        *,
        registry: ToolRegistry,
        worker: Worker,
        max_concurrency: int = 3,
    ) -> None:
        self.registry = registry.readonly()
        self.worker = worker
        self.max_concurrency = max_concurrency
        self._tasks: dict[str, asyncio.Task[str]] = {}
        self._statuses: dict[str, SubagentStatus] = {}

    def spawn(self, task: str) -> str:
        running = sum(status is SubagentStatus.RUNNING for status in self._statuses.values())
        if running >= self.max_concurrency:
            raise SubagentLimitError(f"At most {self.max_concurrency} subagents may run")
        agent_id = str(uuid4())
        self._statuses[agent_id] = SubagentStatus.RUNNING
        self._tasks[agent_id] = asyncio.create_task(self._run(agent_id, task))
        return agent_id

    async def wait(self, agent_id: str, *, wait_seconds: float | None = None) -> str:
        """Return the worker report, optionally giving up after ``wait_seconds``.

        ``asyncio.wait`` is used instead of ``asyncio.wait_for`` on purpose:
        ``wait_for`` cancels the awaited awaitable when the deadline expires,
        which here is the subagent task itself. A timeout must report the
        subagent as still running, not kill it.
        """
        try:
            task = self._tasks[agent_id]
        except KeyError as exc:
            raise KeyError(f"Unknown subagent: {agent_id}") from exc
        if wait_seconds is not None:
            done, _pending = await asyncio.wait({task}, timeout=wait_seconds)
            if not done:
                raise TimeoutError(f"Subagent still running after {wait_seconds:g}s: {agent_id}")
        try:
            return await task
        except asyncio.CancelledError:
            # ``task`` was cancelled, not necessarily the caller. Translate it so
            # ordinary ``except Exception`` handlers can report it.
            if task.cancelled():
                raise SubagentCancelledError(f"Subagent was cancelled: {agent_id}") from None
            raise

    def close(self, agent_id: str) -> None:
        try:
            task = self._tasks[agent_id]
        except KeyError as exc:
            raise KeyError(f"Unknown subagent: {agent_id}") from exc
        task.cancel()
        self._statuses[agent_id] = SubagentStatus.CANCELLED

    def status(self, agent_id: str) -> SubagentStatus:
        try:
            return self._statuses[agent_id]
        except KeyError as exc:
            raise KeyError(f"Unknown subagent: {agent_id}") from exc

    async def _run(self, agent_id: str, task: str) -> str:
        try:
            report = await self.worker(task, self.registry)
        except asyncio.CancelledError:
            self._statuses[agent_id] = SubagentStatus.CANCELLED
            raise
        except Exception:
            self._statuses[agent_id] = SubagentStatus.FAILED
            raise
        self._statuses[agent_id] = SubagentStatus.COMPLETED
        return report
