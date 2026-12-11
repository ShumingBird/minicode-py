from pathlib import Path

import pytest

from minicode_py.context import ContextManager, PromptCacheTracker
from minicode_py.models import (
    ChatMessage,
    MessageRole,
    ModelReply,
    ModelUsage,
    SessionEvent,
    ToolCall,
)
from minicode_py.permissions import PermissionEngine
from minicode_py.providers.mock import MockProvider
from minicode_py.runtime import AgentRuntime
from minicode_py.sessions import SessionStore
from minicode_py.tools.base import ToolContext, ToolRegistry
from minicode_py.workspace import WorkspaceBoundary


def tool_pair_messages() -> list[ChatMessage]:
    """A transcript whose compaction cut lands inside a tool call pair."""
    return [
        ChatMessage(role=MessageRole.SYSTEM, content="SYSTEM-GUARD: never bypass approvals"),
        ChatMessage(role=MessageRole.USER, content="fix the parser"),
        ChatMessage(
            role=MessageRole.ASSISTANT,
            content="",
            tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})],
        ),
        ChatMessage(role=MessageRole.TOOL, content="old tool result", tool_call_id="c1"),
        ChatMessage(role=MessageRole.ASSISTANT, content="progress note"),
        ChatMessage(role=MessageRole.USER, content="recent user"),
        ChatMessage(role=MessageRole.ASSISTANT, content="latest"),
    ]


def orphan_tool_ids(messages: list[ChatMessage]) -> set[str]:
    answered = {tc.id for m in messages if m.role is MessageRole.ASSISTANT for tc in m.tool_calls}
    return {m.tool_call_id for m in messages if m.role is MessageRole.TOOL} - answered


def test_session_store_appends_loads_and_forks(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions", workspace=tmp_path)
    session_id = store.create(name="main")
    store.append(session_id, SessionEvent.user("hello"))
    store.append(session_id, SessionEvent.assistant("world"))

    events = store.load(session_id)
    fork_id = store.fork(session_id, name="experiment")

    assert [event.content for event in events] == ["hello", "world"]
    assert [event.content for event in store.load(fork_id)] == ["hello", "world"]
    assert fork_id != session_id


def test_session_resume_starts_after_latest_compaction_boundary(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions", workspace=tmp_path)
    session_id = store.create()
    store.append(session_id, SessionEvent.user("old"))
    store.append(session_id, SessionEvent.compaction("summary"))
    store.append(session_id, SessionEvent.user("new"))

    assert [event.content for event in store.resume(session_id)] == ["summary", "new"]


def test_session_fts_search_tracks_append_and_delete(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions", workspace=tmp_path)
    first = store.create(name="first")
    second = store.create(name="second")
    store.append(first, SessionEvent.user("Investigate the quartz scheduler regression"))
    store.append(second, SessionEvent.user("Document the billing API"))

    hits = store.search("quartz scheduler", limit=5)

    assert len(hits) == 1
    assert hits[0].session_id == first
    assert hits[0].content.startswith("Investigate")

    store.delete(first)

    assert store.search("quartz scheduler", limit=5) == []


def test_prompt_cache_fingerprint_is_stable_and_order_sensitive() -> None:
    tracker = PromptCacheTracker()

    first = tracker.fingerprint(["system", "tools", "memory"])
    same = tracker.fingerprint(["system", "tools", "memory"])
    reordered = tracker.fingerprint(["tools", "system", "memory"])

    assert first == same
    assert first != reordered


def test_context_manager_uses_provider_usage_and_externalizes_large_results(tmp_path: Path) -> None:
    manager = ContextManager(data_dir=tmp_path, context_window=1000, externalize_above=20)
    usage = ModelUsage(prompt_tokens=700, completion_tokens=25, cached_tokens=300)

    accounting = manager.account([], usage)
    message = ChatMessage(role=MessageRole.TOOL, content="x" * 100, tool_call_id="call-1")
    externalized = manager.externalize(message)

    assert accounting.total_tokens == 725
    assert accounting.ratio == 0.725
    assert accounting.cache_hit_tokens == 300
    assert len(externalized.content) < 100
    assert externalized.artifact_path is not None
    assert Path(externalized.artifact_path).read_text(encoding="utf-8") == "x" * 100


def test_context_externalization_hashes_untrusted_tool_call_id(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    manager = ContextManager(data_dir=data_dir, context_window=100, externalize_above=5)
    message = ChatMessage(
        role=MessageRole.TOOL,
        content="large tool result",
        tool_call_id="../../outside",
    )

    externalized = manager.externalize(message)

    assert externalized.artifact_path is not None
    artifact = Path(externalized.artifact_path).resolve()
    assert artifact.is_relative_to((data_dir / "tool-results").resolve())
    assert not (tmp_path / "outside.txt").exists()


def test_context_compaction_preserves_recent_and_error_messages(tmp_path: Path) -> None:
    manager = ContextManager(data_dir=tmp_path, context_window=100, keep_recent=2)
    messages = [
        ChatMessage(role=MessageRole.SYSTEM, content="SYSTEM-GUARD"),
        ChatMessage(role=MessageRole.USER, content="goal"),
        ChatMessage(role=MessageRole.ASSISTANT, content="old progress", is_error=True),
        ChatMessage(role=MessageRole.TOOL, content="failed", is_error=True),
        ChatMessage(role=MessageRole.USER, content="recent"),
        ChatMessage(role=MessageRole.ASSISTANT, content="latest"),
    ]

    compacted = manager.compact(messages)

    # The original system prompt survives; the summary is a separate message.
    assert compacted[0].role is MessageRole.SYSTEM
    assert compacted[0].content == "SYSTEM-GUARD"
    assert compacted[1].role is MessageRole.SYSTEM
    assert "goal" in compacted[1].content
    # A protected error is retained, but only when it cannot become an orphan.
    assert any(message.content == "old progress" for message in compacted)
    assert [message.content for message in compacted[-2:]] == ["recent", "latest"]


def test_compaction_preserves_the_original_system_prompt(tmp_path: Path) -> None:
    manager = ContextManager(data_dir=tmp_path, context_window=100, keep_recent=3)

    compacted = manager.compact(tool_pair_messages())

    system_messages = [m for m in compacted if m.role is MessageRole.SYSTEM]
    assert system_messages[0].content == "SYSTEM-GUARD: never bypass approvals"
    assert any("SYSTEM-GUARD" in m.content for m in compacted)
    # The summary is an additional boundary message, not a replacement.
    assert len(system_messages) == 2
    assert any("Compacted context." in m.content for m in compacted)


def test_compaction_never_leaves_an_orphan_tool_message(tmp_path: Path) -> None:
    manager = ContextManager(data_dir=tmp_path, context_window=100, keep_recent=3)
    # keep_recent=3 would slice between assistant.tool_calls and its tool result.
    compacted = manager.compact(tool_pair_messages())

    assert orphan_tool_ids(compacted) == set()
    for message in compacted:
        if message.role is MessageRole.TOOL:
            owners = {
                call.id
                for other in compacted
                if other.role is MessageRole.ASSISTANT
                for call in other.tool_calls
            }
            assert message.tool_call_id in owners


def test_compaction_is_idempotent(tmp_path: Path) -> None:
    manager = ContextManager(data_dir=tmp_path, context_window=100, keep_recent=3)
    messages = tool_pair_messages()

    once = manager.compact(messages)
    twice = manager.compact(once)

    assert [m.content for m in once] == [m.content for m in twice]
    assert [m.role for m in once] == [m.role for m in twice]
    # No nested summary: exactly one boundary message survives.
    assert sum("Compacted context." in m.content for m in twice) == 1


@pytest.mark.asyncio
async def test_runtime_compaction_keeps_provider_messages_tool_pair_legal(
    tmp_path: Path,
) -> None:
    workspace = WorkspaceBoundary(tmp_path)
    sessions = SessionStore(tmp_path / "sessions", workspace=tmp_path)
    session_id = sessions.create()
    provider = MockProvider(
        [
            ModelReply(
                tool_calls=[ToolCall(id="c1", name="read_file", arguments={"path": "a.py"})],
                usage=ModelUsage(prompt_tokens=900, completion_tokens=50),
            ),
            ModelReply(
                content="done",
                usage=ModelUsage(prompt_tokens=950, completion_tokens=5),
            ),
        ]
    )
    runtime = AgentRuntime(
        provider=provider,
        tools=ToolRegistry([]),
        context=ToolContext(
            workspace=workspace,
            permissions=PermissionEngine(workspace),
            data_dir=tmp_path,
        ),
        session_store=sessions,
        session_id=session_id,
        context_manager=ContextManager(data_dir=tmp_path, context_window=1000, keep_recent=2),
    )

    _events = [event async for event in runtime.run("fix the parser")]

    # usage= must stay populated above, otherwise compaction never triggers.
    assert len(provider.requests) == 2
    for request in provider.requests:
        answered = {
            call.id
            for message in request.messages
            if message.role is MessageRole.ASSISTANT
            for call in message.tool_calls
        }
        pending = {
            message.tool_call_id for message in request.messages if message.role is MessageRole.TOOL
        }
        assert pending <= answered
        # The runtime system prompt must survive compaction on every request.
        assert any("MiniCode-Py" in message.content for message in request.messages)

    compacted_events = [
        event for event in sessions.load(session_id) if event.type.value == "compaction"
    ]
    assert len(compacted_events) == 1
    # The persisted boundary must be the summary, never the original system prompt.
    assert compacted_events[0].content.startswith("Compacted context.")
    assert "MiniCode-Py" not in compacted_events[0].content


def test_session_store_rejects_path_like_session_id(tmp_path: Path) -> None:
    store = SessionStore(tmp_path / "sessions", workspace=tmp_path)
    victim_metadata = tmp_path / "victim.meta.json"
    victim_events = tmp_path / "victim.jsonl"
    victim_metadata.write_text("{}", encoding="utf-8")
    victim_events.write_text("private", encoding="utf-8")

    with pytest.raises(KeyError, match="Unknown session"):
        store.delete("../victim")

    assert victim_metadata.is_file()
    assert victim_events.is_file()
