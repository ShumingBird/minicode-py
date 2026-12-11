from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, Field

from minicode_py.memory import MemoryKind, MemoryStore
from minicode_py.models import ToolResult
from minicode_py.permissions import ActionKind, ActionRequest
from minicode_py.skills import SkillCatalog, SkillProposalStore
from minicode_py.tools.base import BaseTool, ToolContext


class ProposeMemoryArgs(BaseModel):
    kind: MemoryKind
    title: str = Field(min_length=1, max_length=200)
    content: str = Field(min_length=1, max_length=20_000)
    source_session: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list, max_length=20)


class ProposeMemoryTool(BaseTool):
    name = "propose_memory"
    description = "Create a pending long-term memory proposal for later human review."
    args_model = ProposeMemoryArgs
    mutating = True

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = ProposeMemoryArgs.model_validate(arguments)
        memory_id = self.store.propose(
            kind=args.kind,
            title=args.title,
            content=args.content,
            source_session=args.source_session,
            tags=args.tags,
        )
        return ToolResult.success(
            "Created a pending memory proposal",
            metadata={"memory_id": memory_id, "status": "pending"},
            next_actions=["Ask the user to approve or reject the proposal"],
        )


class SearchMemoryArgs(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=20)


class SearchMemoryTool(BaseTool):
    name = "search_memory"
    description = "Search approved long-term memories using SQLite FTS5."
    args_model = SearchMemoryArgs

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = SearchMemoryArgs.model_validate(arguments)
        records = self.store.search(args.query, limit=args.limit)
        content = "\n\n".join(
            f"[{record.kind.value}] {record.title}\n{record.content}" for record in records
        )
        return ToolResult.success(
            f"Found {len(records)} approved memories",
            content=content,
            metadata={"memory_ids": [record.id for record in records]},
        )


class ReviewMemoryArgs(BaseModel):
    memory_id: str
    decision: str = Field(pattern="^(approve|reject)$")


class ReviewMemoryTool(BaseTool):
    name = "review_memory"
    description = "Approve or reject a pending long-term memory."
    args_model = ReviewMemoryArgs
    mutating = True

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = ReviewMemoryArgs.model_validate(arguments)
        approved = await context.authorize(
            ActionRequest(
                kind=ActionKind.WRITE,
                target=".minicode-py/memory.db",
                reason=f"{args.decision} memory {args.memory_id}",
            )
        )
        if not approved:
            return ToolResult.warning("Memory review was not approved", code="permission_denied")
        if args.decision == "approve":
            self.store.approve(args.memory_id)
            return ToolResult.success("Memory approved")
        self.store.reject(args.memory_id)
        return ToolResult.success("Memory rejected")


class LoadSkillArgs(BaseModel):
    name: str = Field(min_length=1)


class LoadSkillTool(BaseTool):
    name = "load_skill"
    description = "Load the complete instructions for a discovered skill."
    args_model = LoadSkillArgs

    def __init__(self, catalog: SkillCatalog) -> None:
        self.catalog = catalog

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = LoadSkillArgs.model_validate(arguments)
        skill = self.catalog.load(args.name)
        return ToolResult.success(
            f"Loaded skill {skill.name}",
            content=skill.content,
            artifacts=[str(skill.path)],
            metadata={"tags": skill.tags, "description": skill.description},
        )


class RankSkillsArgs(BaseModel):
    query: str = Field(min_length=1)
    limit: int = Field(default=5, ge=1, le=5)


class RankSkillsTool(BaseTool):
    name = "rank_skills"
    description = "Rank skill summaries for a task before loading a full skill."
    args_model = RankSkillsArgs

    def __init__(self, catalog: SkillCatalog) -> None:
        self.catalog = catalog

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = RankSkillsArgs.model_validate(arguments)
        ranked = self.catalog.rank(args.query, limit=args.limit)
        content = json.dumps(
            [
                {"name": skill.name, "description": skill.description, "tags": skill.tags}
                for skill in ranked
            ],
            ensure_ascii=False,
        )
        return ToolResult.success(f"Ranked {len(ranked)} skills", content=content)


class ProposeSkillArgs(BaseModel):
    name: str = Field(min_length=1, max_length=64, pattern=r"^[a-z0-9][a-z0-9-]*$")
    description: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=50_000)
    source_session: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list, max_length=20)


class ProposeSkillTool(BaseTool):
    name = "propose_skill"
    description = "Create a pending Skill proposal for human review."
    args_model = ProposeSkillArgs
    mutating = True

    def __init__(self, store: SkillProposalStore) -> None:
        self.store = store

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = ProposeSkillArgs.model_validate(arguments)
        proposal_id = self.store.propose(
            name=args.name,
            description=args.description,
            content=args.content,
            source_session=args.source_session,
            tags=args.tags,
        )
        return ToolResult.success(
            "Created a pending Skill proposal",
            metadata={"proposal_id": proposal_id, "status": "pending"},
            next_actions=["Ask the user to approve or reject the Skill proposal"],
        )


class ReviewSkillArgs(BaseModel):
    proposal_id: str = Field(min_length=1)
    decision: str = Field(pattern="^(approve|reject)$")


class ReviewSkillTool(BaseTool):
    name = "review_skill"
    description = "Approve or reject a pending Skill proposal."
    args_model = ReviewSkillArgs
    mutating = True

    def __init__(self, store: SkillProposalStore, destination: Path) -> None:
        self.store = store
        self.destination = destination

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = ReviewSkillArgs.model_validate(arguments)
        target = f".minicode-py/skills/{args.proposal_id}/SKILL.md"
        approved = await context.authorize(
            ActionRequest(
                kind=ActionKind.WRITE,
                target=target,
                reason=f"{args.decision} Skill proposal {args.proposal_id}",
            )
        )
        if not approved:
            return ToolResult.warning("Skill review was not approved", code="permission_denied")
        try:
            if args.decision == "approve":
                path = self.store.approve(args.proposal_id, self.destination)
                return ToolResult.success(
                    "Approved Skill proposal",
                    artifacts=[str(path)],
                    metadata={"proposal_id": args.proposal_id, "status": "approved"},
                )
            self.store.reject(args.proposal_id)
        except (FileExistsError, KeyError, ValueError) as exc:
            return ToolResult.error(
                "Skill proposal review failed",
                code="skill_review_error",
                content=str(exc),
                retryable=False,
            )
        return ToolResult.success(
            "Rejected Skill proposal",
            metadata={"proposal_id": args.proposal_id, "status": "rejected"},
        )
