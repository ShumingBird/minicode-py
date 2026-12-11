from __future__ import annotations

import hashlib
from pathlib import Path

from pydantic import BaseModel

from minicode_py.models import ChatMessage, MessageRole, ModelUsage

_COMPACTION_BOUNDARY_PREFIX = "Compacted context."


class ContextAccounting(BaseModel):
    total_tokens: int
    ratio: float
    cache_hit_tokens: int
    source: str


class CacheMetrics(BaseModel):
    fingerprint: str
    requests: int = 0
    prompt_tokens: int = 0
    cached_tokens: int = 0

    @property
    def hit_ratio(self) -> float:
        if self.prompt_tokens == 0:
            return 0.0
        return self.cached_tokens / self.prompt_tokens


class PromptCacheTracker:
    def __init__(self) -> None:
        self._metrics: dict[str, CacheMetrics] = {}

    def fingerprint(self, segments: list[str]) -> str:
        digest = hashlib.sha256()
        for segment in segments:
            encoded = segment.encode("utf-8")
            digest.update(len(encoded).to_bytes(8, "big"))
            digest.update(encoded)
        return digest.hexdigest()

    def observe(self, fingerprint: str, usage: ModelUsage) -> None:
        metrics = self._metrics.setdefault(fingerprint, CacheMetrics(fingerprint=fingerprint))
        metrics.requests += 1
        metrics.prompt_tokens += usage.prompt_tokens
        metrics.cached_tokens += usage.cached_tokens

    def metrics(self, fingerprint: str) -> CacheMetrics:
        return self._metrics.get(fingerprint, CacheMetrics(fingerprint=fingerprint)).model_copy()


class ContextManager:
    def __init__(
        self,
        *,
        data_dir: Path,
        context_window: int,
        externalize_above: int = 16_384,
        preview_bytes: int = 4096,
        keep_recent: int = 8,
    ) -> None:
        self.data_dir = data_dir
        self.context_window = context_window
        self.externalize_above = externalize_above
        self.preview_bytes = preview_bytes
        self.keep_recent = keep_recent

    def account(
        self, messages: list[ChatMessage], usage: ModelUsage | None = None
    ) -> ContextAccounting:
        if usage is not None:
            total = usage.total_tokens
            return ContextAccounting(
                total_tokens=total,
                ratio=total / self.context_window,
                cache_hit_tokens=usage.cached_tokens,
                source="provider",
            )
        estimated = sum(max(1, len(message.content) // 4) for message in messages)
        return ContextAccounting(
            total_tokens=estimated,
            ratio=estimated / self.context_window,
            cache_hit_tokens=0,
            source="estimate",
        )

    def externalize(self, message: ChatMessage) -> ChatMessage:
        encoded = message.content.encode("utf-8")
        if len(encoded) <= self.externalize_above:
            return message
        results_dir = self.data_dir / "tool-results"
        results_dir.mkdir(parents=True, exist_ok=True)
        identity_source = (message.tool_call_id or "").encode("utf-8") + b"\0" + encoded
        identity = hashlib.sha256(identity_source).hexdigest()[:24]
        path = results_dir / f"{identity}.txt"
        path.write_text(message.content, encoding="utf-8")
        preview_limit = min(self.preview_bytes, max(1, self.externalize_above // 2))
        preview = encoded[:preview_limit].decode("utf-8", errors="replace")
        reference = path.relative_to(self.data_dir).as_posix()
        replacement = f"{preview}\n\n[Full tool result: {reference}]"
        return message.model_copy(update={"content": replacement, "artifact_path": str(path)})

    def compact(self, messages: list[ChatMessage]) -> list[ChatMessage]:
        """Collapse older context while keeping three invariants.

        1. The leading SYSTEM message is preserved verbatim, so the safety
           constraints assembled by the runtime are never replaced by a summary.
        2. Tool messages are cut as a unit with the assistant ``tool_calls`` that
           produced them, so no ``role=tool`` message is ever left orphaned.
        3. Compacting an already-compacted transcript is a no-op, so repeated
           threshold crossings cannot nest summaries.
        """
        if len(messages) <= self.keep_recent:
            return messages

        # Invariant 1: keep the leading system prompt untouched.
        leading = [messages[0]] if messages[0].role is MessageRole.SYSTEM else []
        old_start = len(leading)

        # Invariant 2: never start the kept tail in the middle of a tool pair.
        cut = max(old_start, len(messages) - self.keep_recent)
        while cut < len(messages) and messages[cut].role is MessageRole.TOOL:
            cut += 1
        old = messages[old_start:cut]
        recent = messages[cut:]

        previous_boundary = _find_compaction_boundary(messages)
        collapsible = [
            message
            for index, message in enumerate(old, start=old_start)
            if index != previous_boundary and not message.is_error
        ]
        if not collapsible:
            # Invariant 3: nothing new to collapse, so re-compacting is a no-op.
            return messages

        protected = [
            message
            for index, message in enumerate(old, start=old_start)
            if index != previous_boundary and message.is_error
        ]

        first_user = _original_task(messages, previous_boundary)
        summary = (
            f"{_COMPACTION_BOUNDARY_PREFIX} Original task: {first_user}\n"
            f"Collapsed {len(old)} earlier messages. Preserve referenced artifacts and error state."
        )
        boundary_message = ChatMessage(role=MessageRole.SYSTEM, content=summary)
        compacted = [*leading, boundary_message, *protected, *recent]
        # Invariant 2, output side: a tool message whose owner was collapsed is
        # dropped rather than shipped to the provider as an illegal orphan.
        return _drop_orphan_tools(compacted)


def _find_compaction_boundary(messages: list[ChatMessage]) -> int | None:
    for index, message in enumerate(messages):
        if message.role is MessageRole.SYSTEM and message.content.startswith(
            _COMPACTION_BOUNDARY_PREFIX
        ):
            return index
    return None


def _original_task(messages: list[ChatMessage], boundary: int | None) -> str:
    """Prefer the original user task recorded by an earlier boundary."""
    if boundary is not None:
        recorded = messages[boundary].content
        marker = "Original task: "
        if marker in recorded:
            return recorded.split(marker, 1)[1].splitlines()[0]
    return next((message.content for message in messages if message.role is MessageRole.USER), "")


def _drop_orphan_tools(messages: list[ChatMessage]) -> list[ChatMessage]:
    """Remove tool messages that no assistant ``tool_calls`` entry answers."""
    owned_ids = {
        call.id
        for message in messages
        if message.role is MessageRole.ASSISTANT
        for call in message.tool_calls
    }
    return [
        message
        for message in messages
        if message.role is not MessageRole.TOOL or message.tool_call_id in owned_ids
    ]


def compaction_summary(messages: list[ChatMessage]) -> str:
    """Return the compaction boundary text currently present, if any."""
    boundary = _find_compaction_boundary(messages)
    return "" if boundary is None else messages[boundary].content
