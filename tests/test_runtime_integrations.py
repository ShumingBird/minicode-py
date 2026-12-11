import json
from pathlib import Path

import pytest

from minicode_py.context import ContextManager, PromptCacheTracker
from minicode_py.memory import MemoryKind, MemoryStatus, MemoryStore
from minicode_py.models import ModelReply, ModelUsage, SessionEvent, ToolCall
from minicode_py.permissions import PermissionEngine
from minicode_py.providers.mock import MockProvider
from minicode_py.runtime import AgentRuntime
from minicode_py.sessions import SessionStore
from minicode_py.skills import SkillCatalog, SkillProposalStatus, SkillProposalStore
from minicode_py.tools.base import ToolContext, ToolRegistry
from minicode_py.tools.extensions import (
    LoadSkillTool,
    ProposeMemoryTool,
    ProposeSkillTool,
    ReviewMemoryTool,
    ReviewSkillTool,
    SearchMemoryTool,
)
from minicode_py.tools.files import ReadFileTool
from minicode_py.workspace import WorkspaceBoundary


def make_context(tmp_path: Path) -> ToolContext:
    workspace = WorkspaceBoundary(tmp_path)
    return ToolContext(
        workspace=workspace,
        permissions=PermissionEngine(workspace),
        data_dir=tmp_path / ".data",
    )


@pytest.mark.asyncio
async def test_runtime_persists_session_and_externalizes_tool_result(tmp_path: Path) -> None:
    (tmp_path / "large.txt").write_text("0123456789" * 10, encoding="utf-8")
    sessions = SessionStore(tmp_path / ".data" / "sessions", workspace=tmp_path)
    session_id = sessions.create()
    manager = ContextManager(
        data_dir=tmp_path / ".data", context_window=1000, externalize_above=20, preview_bytes=10
    )
    provider = MockProvider(
        [
            ModelReply(
                tool_calls=[ToolCall(id="read", name="read_file", arguments={"path": "large.txt"})],
                usage=ModelUsage(prompt_tokens=100, completion_tokens=10, cached_tokens=30),
            ),
            ModelReply(content="done"),
        ]
    )
    runtime = AgentRuntime(
        provider=provider,
        tools=ToolRegistry([ReadFileTool()]),
        context=make_context(tmp_path),
        session_store=sessions,
        session_id=session_id,
        context_manager=manager,
    )

    _events = [event async for event in runtime.run("read it")]
    stored = sessions.load(session_id)

    assert [event.type.value for event in stored] == [
        "user",
        "tool_call",
        "tool_result",
        "assistant",
    ]
    assert "Full tool result" in provider.requests[1].messages[-1].content
    assert list((tmp_path / ".data" / "tool-results").glob("*.txt"))


def test_prompt_cache_tracker_accumulates_provider_observations() -> None:
    tracker = PromptCacheTracker()
    fingerprint = tracker.fingerprint(["system", "tools"])

    tracker.observe(
        fingerprint, ModelUsage(prompt_tokens=100, completion_tokens=10, cached_tokens=60)
    )
    tracker.observe(
        fingerprint, ModelUsage(prompt_tokens=90, completion_tokens=8, cached_tokens=70)
    )
    metrics = tracker.metrics(fingerprint)

    assert metrics.requests == 2
    assert metrics.cached_tokens == 130
    assert metrics.prompt_tokens == 190
    assert metrics.hit_ratio == pytest.approx(130 / 190)


@pytest.mark.asyncio
async def test_memory_and_skill_tools_use_reviewed_stores(tmp_path: Path) -> None:
    memory = MemoryStore(tmp_path / "memory.db")
    project_skills = tmp_path / "skills"
    skill_dir = project_skills / "pytest"
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        "---\nname: pytest\ndescription: Run tests\ntags: [python]\n---\nUse uv run pytest.\n",
        encoding="utf-8",
    )
    skills = SkillCatalog([project_skills])
    skills.scan()
    context = make_context(tmp_path)

    propose = ProposeMemoryTool(memory)
    search = SearchMemoryTool(memory)
    load = LoadSkillTool(skills)

    proposed = await propose.invoke(
        {
            "kind": MemoryKind.EXPERIENCE.value,
            "title": "Focused tests",
            "content": "Run focused pytest first.",
            "source_session": "s1",
            "tags": ["pytest"],
        },
        context,
    )
    memory_id = proposed.metadata["memory_id"]
    assert memory.get(memory_id).status is MemoryStatus.PENDING
    memory.approve(memory_id)

    found = await search.invoke({"query": "pytest"}, context)
    loaded = await load.invoke({"name": "pytest"}, context)

    assert "Focused tests" in found.content
    assert "uv run pytest" in loaded.content


@pytest.mark.asyncio
async def test_runtime_resume_includes_prior_session_context(tmp_path: Path) -> None:
    sessions = SessionStore(tmp_path / ".data" / "sessions", workspace=tmp_path)
    session_id = sessions.create()
    sessions.append(session_id, SessionEvent.user("The target module is billing.py"))
    sessions.append(session_id, SessionEvent.assistant("I found the invoice parser."))
    provider = MockProvider([ModelReply(content="continued")])
    runtime = AgentRuntime(
        provider=provider,
        tools=ToolRegistry([]),
        context=make_context(tmp_path),
        session_store=sessions,
        session_id=session_id,
    )

    events = [event async for event in runtime.run("continue the task")]
    first_request = provider.requests[0]

    assert events[-1].content == "continued"
    assert any("billing.py" in message.content for message in first_request.messages)
    assert any("invoice parser" in message.content for message in first_request.messages)


@pytest.mark.asyncio
async def test_skill_proposals_require_review_before_activation(tmp_path: Path) -> None:
    proposals = SkillProposalStore(tmp_path / ".data" / "skill-proposals")
    destination = tmp_path / ".minicode-py" / "skills"
    context = make_context(tmp_path)
    propose = ProposeSkillTool(proposals)
    review = ReviewSkillTool(proposals, destination)

    pending = await propose.invoke(
        {
            "name": "generated-checks",
            "description": "Generated verification checks",
            "content": "Run the focused verification suite.",
            "source_session": "s1",
            "tags": ["testing"],
        },
        context,
    )
    proposal_id = str(pending.metadata["proposal_id"])

    assert proposals.get(proposal_id).status is SkillProposalStatus.PENDING
    assert not destination.exists()

    async def approve(_request: object) -> bool:
        return True

    context.approver = approve

    approved = await review.invoke({"proposal_id": proposal_id, "decision": "approve"}, context)

    assert approved.status.value == "success"
    assert (destination / "generated-checks" / "SKILL.md").is_file()
    assert proposals.get(proposal_id).status is SkillProposalStatus.APPROVED


def test_skill_proposal_store_rejects_path_like_id(tmp_path: Path) -> None:
    proposals = SkillProposalStore(tmp_path / "proposals")
    outside = tmp_path / "outside.json"
    outside.write_text("{}", encoding="utf-8")

    with pytest.raises(KeyError, match="Unknown skill proposal"):
        proposals.get("../outside")


@pytest.mark.asyncio
async def test_review_memory_denies_without_approval(tmp_path: Path) -> None:
    """Rejecting the WRITE prompt must leave the memory pending, not approve it."""
    store = MemoryStore(tmp_path / ".data" / "memory.db")
    memory_id = store.propose(
        kind=MemoryKind.EXPERIENCE,
        title="Pending lesson",
        content="Should stay pending.",
        source_session="s1",
    )
    review = ReviewMemoryTool(store)

    result = await review.invoke(
        {"memory_id": memory_id, "decision": "approve"}, make_context(tmp_path)
    )

    assert result.status.value == "warning"
    assert result.metadata["code"] == "permission_denied"
    assert store.get(memory_id).status is MemoryStatus.PENDING


@pytest.mark.asyncio
async def test_review_memory_approves_and_rejects_approved_entries(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / ".data" / "memory.db")
    keep = store.propose(
        kind=MemoryKind.EXPERIENCE,
        title="Keep me",
        content="Approved lesson.",
        source_session="s1",
    )
    drop = store.propose(
        kind=MemoryKind.FAILURE,
        title="Drop me",
        content="Rejected lesson.",
        source_session="s1",
    )
    review = ReviewMemoryTool(store)
    context = make_context(tmp_path)

    async def approve(_request: object) -> bool:
        return True

    context.approver = approve

    approved = await review.invoke({"memory_id": keep, "decision": "approve"}, context)
    rejected = await review.invoke({"memory_id": drop, "decision": "reject"}, context)

    assert approved.status.value == "success"
    assert approved.summary == "Memory approved"
    assert rejected.status.value == "success"
    assert rejected.summary == "Memory rejected"
    assert store.get(keep).status is MemoryStatus.APPROVED
    assert store.get(drop).status is MemoryStatus.REJECTED
    # Only the approved entry is searchable afterwards.
    assert [record.id for record in store.search("lesson")] == [keep]


@pytest.mark.asyncio
async def test_review_memory_summaries_are_spelled_as_english_words(tmp_path: Path) -> None:
    """Guard the decision-word join: "reject" + "d" used to yield "rejectd"."""
    store = MemoryStore(tmp_path / ".data" / "memory.db")
    ids = [
        store.propose(
            kind=MemoryKind.EXPERIENCE,
            title=title,
            content=f"{title} content",
            source_session="s1",
        )
        for title in ("Keep me", "Drop me")
    ]
    review = ReviewMemoryTool(store)
    context = make_context(tmp_path)

    async def approve(_request: object) -> bool:
        return True

    context.approver = approve

    summaries = {}
    for memory_id, decision in zip(ids, ("approve", "reject"), strict=True):
        result = await review.invoke({"memory_id": memory_id, "decision": decision}, context)
        summaries[decision] = result.summary

    assert summaries == {"approve": "Memory approved", "reject": "Memory rejected"}
    assert not any("rejectd" in summary for summary in summaries.values())


@pytest.mark.asyncio
async def test_review_skill_denies_without_approval(tmp_path: Path) -> None:
    proposals = SkillProposalStore(tmp_path / ".data" / "skill-proposals")
    destination = tmp_path / ".minicode-py" / "skills"
    proposal_id = proposals.propose(
        name="gated-skill",
        description="Gated skill",
        content="Body.",
        source_session="s1",
    )
    review = ReviewSkillTool(proposals, destination)

    result = await review.invoke(
        {"proposal_id": proposal_id, "decision": "approve"}, make_context(tmp_path)
    )

    assert result.status.value == "warning"
    assert result.metadata["code"] == "permission_denied"
    assert not destination.exists()
    assert proposals.get(proposal_id).status is SkillProposalStatus.PENDING


@pytest.mark.asyncio
async def test_review_skill_rejects_and_reports_unknown_proposal(tmp_path: Path) -> None:
    proposals = SkillProposalStore(tmp_path / ".data" / "skill-proposals")
    destination = tmp_path / ".minicode-py" / "skills"
    proposal_id = proposals.propose(
        name="rejected-skill",
        description="Rejected skill",
        content="Body.",
        source_session="s1",
    )
    review = ReviewSkillTool(proposals, destination)
    context = make_context(tmp_path)

    async def approve(_request: object) -> bool:
        return True

    context.approver = approve

    rejected = await review.invoke({"proposal_id": proposal_id, "decision": "reject"}, context)

    missing = await review.invoke(
        {"proposal_id": "00000000-0000-4000-8000-000000000000", "decision": "approve"},
        context,
    )

    assert rejected.status.value == "success"
    assert rejected.metadata["status"] == "rejected"
    assert proposals.get(proposal_id).status is SkillProposalStatus.REJECTED
    assert not destination.exists()
    assert missing.status.value == "error"
    assert missing.metadata["code"] == "skill_review_error"
    assert missing.retryable is False


def test_skill_proposal_store_rejects_tampered_internal_id(tmp_path: Path) -> None:
    proposals = SkillProposalStore(tmp_path / "proposals")
    proposal_id = proposals.propose(
        name="safe-skill",
        description="Safe skill",
        content="Run safe checks.",
        source_session="s1",
    )
    path = proposals.root / f"{proposal_id}.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["id"] = "../outside"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="UUID"):
        proposals.reject(proposal_id)
