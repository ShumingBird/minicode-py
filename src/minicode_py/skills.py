from __future__ import annotations

import math
import re
from collections import Counter
from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from uuid import UUID, uuid4

import yaml
from pydantic import BaseModel, Field


class Skill(BaseModel):
    name: str
    description: str
    tags: list[str] = Field(default_factory=list)
    content: str
    path: Path


class SkillProposalStatus(StrEnum):
    PENDING = "pending"
    APPROVED = "approved"
    REJECTED = "rejected"


class SkillProposal(BaseModel):
    id: UUID
    name: str = Field(min_length=1, pattern=r"^[a-z0-9][a-z0-9-]{0,63}$")
    description: str = Field(min_length=1, max_length=500)
    content: str = Field(min_length=1, max_length=50_000)
    source_session: str = Field(min_length=1)
    tags: list[str] = Field(default_factory=list, max_length=20)
    status: SkillProposalStatus = SkillProposalStatus.PENDING
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SkillProposalStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)

    def propose(
        self,
        *,
        name: str,
        description: str,
        content: str,
        source_session: str,
        tags: list[str] | None = None,
    ) -> str:
        proposal = SkillProposal(
            id=uuid4(),
            name=name,
            description=description,
            content=content,
            source_session=source_session,
            tags=tags or [],
        )
        self._write(proposal)
        return str(proposal.id)

    def get(self, proposal_id: str) -> SkillProposal:
        try:
            canonical = str(UUID(proposal_id))
        except ValueError as exc:
            raise KeyError(f"Unknown skill proposal: {proposal_id}") from exc
        if proposal_id != canonical:
            raise KeyError(f"Unknown skill proposal: {proposal_id}")
        path = self.root / f"{canonical}.json"
        if not path.is_file():
            raise KeyError(f"Unknown skill proposal: {proposal_id}")
        return SkillProposal.model_validate_json(path.read_text(encoding="utf-8"))

    def list_pending(self) -> list[SkillProposal]:
        proposals = []
        for path in sorted(self.root.glob("*.json")):
            proposal = SkillProposal.model_validate_json(path.read_text(encoding="utf-8"))
            if proposal.status is SkillProposalStatus.PENDING:
                proposals.append(proposal)
        return proposals

    def approve(self, proposal_id: str, destination: Path) -> Path:
        proposal = self.get(proposal_id)
        if proposal.status is not SkillProposalStatus.PENDING:
            raise ValueError("Skill proposal has already been reviewed")
        skill_path = destination / proposal.name / "SKILL.md"
        if skill_path.exists():
            raise FileExistsError(f"Skill already exists: {proposal.name}")
        skill_path.parent.mkdir(parents=True, exist_ok=True)
        metadata = yaml.safe_dump(
            {
                "name": proposal.name,
                "description": proposal.description,
                "tags": proposal.tags,
            },
            sort_keys=False,
        ).strip()
        skill_path.write_text(
            f"---\n{metadata}\n---\n\n{proposal.content.strip()}\n", encoding="utf-8"
        )
        self._write(proposal.model_copy(update={"status": SkillProposalStatus.APPROVED}))
        return skill_path

    def reject(self, proposal_id: str) -> None:
        proposal = self.get(proposal_id)
        if proposal.status is not SkillProposalStatus.PENDING:
            raise ValueError("Skill proposal has already been reviewed")
        self._write(proposal.model_copy(update={"status": SkillProposalStatus.REJECTED}))

    def _write(self, proposal: SkillProposal) -> None:
        temporary = self.root / f".{proposal.id}.tmp"
        temporary.write_text(proposal.model_dump_json(indent=2), encoding="utf-8")
        temporary.replace(self.root / f"{proposal.id}.json")


class SkillParseError(ValueError):
    """Raised when a SKILL.md file cannot be turned into a Skill."""


class SkillCatalog:
    def __init__(self, roots: list[Path]) -> None:
        self.roots = roots
        self._skills: dict[str, Skill] = {}
        self._errors: list[tuple[Path, str]] = []

    @property
    def errors(self) -> list[tuple[Path, str]]:
        """Files that failed to parse on the most recent scan, with the reason."""
        return list(self._errors)

    def scan(self) -> list[Skill]:
        discovered: dict[str, Skill] = {}
        errors: list[tuple[Path, str]] = []
        for root in self.roots:
            if not root.is_dir():
                continue
            for path in sorted(root.glob("*/SKILL.md")):
                try:
                    skill = self._parse(path)
                except (SkillParseError, OSError) as exc:
                    errors.append((path, str(exc)))
                    continue
                discovered[skill.name] = skill
        self._skills = discovered
        self._errors = errors
        return list(discovered.values())

    def load(self, name: str) -> Skill:
        try:
            return self._skills[name]
        except KeyError as exc:
            raise KeyError(f"Unknown skill: {name}") from exc

    def rank(self, query: str, *, limit: int = 5) -> list[Skill]:
        query_terms = self._terms(query)
        documents = {
            name: self._terms(f"{skill.name} {skill.description} {' '.join(skill.tags)}")
            for name, skill in self._skills.items()
        }
        scores: list[tuple[float, Skill]] = []
        for name, terms in documents.items():
            counts = Counter(terms)
            score = 0.0
            for term in query_terms:
                document_frequency = sum(term in candidate for candidate in documents.values())
                inverse_frequency = math.log((len(documents) + 1) / (document_frequency + 1)) + 1
                score += counts[term] * inverse_frequency
            if score > 0:
                scores.append((score, self._skills[name]))
        scores.sort(key=lambda item: (-item[0], item[1].name))
        return [skill for _, skill in scores[:limit]]

    @staticmethod
    def _terms(text: str) -> list[str]:
        return re.findall(r"[\w-]+", text.casefold(), flags=re.UNICODE)

    @staticmethod
    def _parse(path: Path) -> Skill:
        raw = path.read_text(encoding="utf-8")
        if not raw.startswith("---\n"):
            raise SkillParseError(f"Skill is missing YAML frontmatter: {path}")
        try:
            frontmatter, content = raw[4:].split("\n---\n", maxsplit=1)
        except ValueError as exc:
            raise SkillParseError(f"Skill frontmatter is not closed: {path}") from exc
        try:
            metadata = yaml.safe_load(frontmatter) or {}
        except yaml.YAMLError as exc:
            raise SkillParseError(f"Skill frontmatter is not valid YAML: {path}") from exc
        if not isinstance(metadata, dict):
            raise SkillParseError(
                f"Skill frontmatter must be a mapping, got {type(metadata).__name__}: {path}"
            )
        if "name" not in metadata:
            raise SkillParseError(f"Skill frontmatter is missing 'name': {path}")
        tags = metadata.get("tags", [])
        if not isinstance(tags, list):
            raise SkillParseError(f"Skill frontmatter 'tags' must be a list: {path}")
        return Skill(
            name=str(metadata["name"]),
            description=str(metadata.get("description", "")),
            tags=[str(tag) for tag in tags],
            content=content.strip(),
            path=path,
        )
