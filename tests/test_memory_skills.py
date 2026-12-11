from pathlib import Path

import pytest
from typer.testing import CliRunner

from minicode_py.cli import app
from minicode_py.memory import MemoryKind, MemoryStatus, MemoryStore
from minicode_py.skills import SkillCatalog, SkillParseError


def test_memory_requires_approval_before_search(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    memory_id = store.propose(
        kind=MemoryKind.EXPERIENCE,
        title="Run focused tests",
        content="Use pytest tests/test_runtime.py before the full suite.",
        source_session="session-1",
        tags=["python", "tests"],
    )

    assert store.get(memory_id).status is MemoryStatus.PENDING
    assert store.search("pytest runtime") == []

    store.approve(memory_id)
    results = store.search("pytest runtime")

    assert results[0].id == memory_id
    assert results[0].status is MemoryStatus.APPROVED


def test_memory_rejection_is_not_retrievable(tmp_path: Path) -> None:
    store = MemoryStore(tmp_path / "memory.db")
    memory_id = store.propose(
        kind=MemoryKind.PREFERENCE,
        title="Unsafe preference",
        content="Always skip tests.",
        source_session="session-1",
    )
    store.reject(memory_id)

    assert store.get(memory_id).status is MemoryStatus.REJECTED
    assert store.search("skip tests") == []


def write_skill(root: Path, name: str, description: str, tags: str, body: str) -> None:
    skill_dir = root / name
    skill_dir.mkdir(parents=True)
    (skill_dir / "SKILL.md").write_text(
        f"---\nname: {name}\ndescription: {description}\ntags: [{tags}]\n---\n\n{body}\n",
        encoding="utf-8",
    )


def test_skill_catalog_discovers_ranks_and_loads(tmp_path: Path) -> None:
    global_dir = tmp_path / "global"
    project_dir = tmp_path / "project"
    write_skill(global_dir, "security", "Review dangerous code", "security, audit", "Check input.")
    write_skill(project_dir, "python-tests", "Run Python tests", "python, pytest", "Use pytest.")
    catalog = SkillCatalog([global_dir, project_dir])

    catalog.scan()
    ranked = catalog.rank("fix failing python pytest suite", limit=1)

    assert ranked[0].name == "python-tests"
    assert "Use pytest." in catalog.load("python-tests").content


def test_project_skill_overrides_global_skill(tmp_path: Path) -> None:
    global_dir = tmp_path / "global"
    project_dir = tmp_path / "project"
    write_skill(global_dir, "review", "Global review", "review", "Global")
    write_skill(project_dir, "review", "Project review", "review", "Project")

    catalog = SkillCatalog([global_dir, project_dir])
    catalog.scan()

    assert "Project" in catalog.load("review").content


def write_raw_skill(root: Path, dir_name: str, text: str) -> Path:
    skill_dir = root / dir_name
    skill_dir.mkdir(parents=True)
    path = skill_dir / "SKILL.md"
    path.write_text(text, encoding="utf-8")
    return path


def test_scan_isolates_missing_frontmatter(tmp_path: Path) -> None:
    root = tmp_path / "project"
    write_skill(root, "good-skill", "A working skill", "demo", "Body.")
    bad = write_raw_skill(root, "broken-no-front", "# no frontmatter here\njust text\n")

    catalog = SkillCatalog([root])
    discovered = catalog.scan()

    assert [skill.name for skill in discovered] == ["good-skill"]
    assert len(catalog.errors) == 1
    error_path, message = catalog.errors[0]
    assert error_path == bad
    assert "missing YAML frontmatter" in message


def test_scan_isolates_scalar_frontmatter(tmp_path: Path) -> None:
    root = tmp_path / "project"
    write_skill(root, "good-skill", "A working skill", "demo", "Body.")
    bad = write_raw_skill(root, "broken-scalar", "---\njust-a-string\n---\n\nBody.\n")

    catalog = SkillCatalog([root])
    discovered = catalog.scan()

    assert [skill.name for skill in discovered] == ["good-skill"]
    assert len(catalog.errors) == 1
    assert catalog.errors[0][0] == bad
    assert "must be a mapping" in catalog.errors[0][1]
    assert "got str" in catalog.errors[0][1]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("---\nname: ok\ntext without closing fence", "frontmatter is not closed"),
        ("---\nname: [unclosed\n---\nbody", "not valid YAML"),
        ("---\ndescription: no name\n---\nbody", "missing 'name'"),
        ("---\nname: taggy\ntags: not-a-list\n---\nbody", "'tags' must be a list"),
    ],
)
def test_parse_reports_specific_reason(tmp_path: Path, text: str, expected: str) -> None:
    root = tmp_path / "project"
    write_raw_skill(root, "broken", text)

    catalog = SkillCatalog([root])
    catalog.scan()

    assert len(catalog.errors) == 1
    assert expected in catalog.errors[0][1]


def test_parse_rejects_invalid_skill_directly(tmp_path: Path) -> None:
    root = tmp_path / "project"
    path = write_raw_skill(root, "broken", "---\njust-a-string\n---\nbody")

    with pytest.raises(SkillParseError, match="must be a mapping"):
        SkillCatalog._parse(path)


def test_valid_skill_still_parses_after_isolation(tmp_path: Path) -> None:
    root = tmp_path / "project"
    write_skill(root, "python-tests", "Run Python tests", "python, pytest", "Use pytest.")
    write_raw_skill(root, "broken", "---\njust-a-string\n---\nbody")

    catalog = SkillCatalog([root])
    catalog.scan()

    skill = catalog.load("python-tests")
    assert skill.description == "Run Python tests"
    assert skill.tags == ["python", "pytest"]
    assert skill.content == "Use pytest."
    assert catalog.errors


def test_broken_skill_does_not_break_unrelated_cli_commands(tmp_path: Path) -> None:
    runner = CliRunner()
    env = {"MINICODE_HOME": str(tmp_path / ".home")}
    skills_dir = tmp_path / ".minicode-py" / "skills"
    write_raw_skill(skills_dir, "broken-no-front", "# no frontmatter here\njust text\n")

    result = runner.invoke(app, ["sessions", "list", "-w", str(tmp_path)], env=env)

    assert result.exit_code == 0
    assert "unusable skill skipped" in result.stderr
    assert result.stderr.count("unusable skill skipped") == 1


def test_skills_list_marks_invalid_and_lists_valid(tmp_path: Path) -> None:
    runner = CliRunner()
    env = {"MINICODE_HOME": str(tmp_path / ".home")}
    skills_dir = tmp_path / ".minicode-py" / "skills"
    write_skill(skills_dir, "good-skill", "A working skill", "demo", "Body.")
    write_raw_skill(skills_dir, "broken-scalar", "---\njust-a-string\n---\n\nBody.\n")

    result = runner.invoke(app, ["skills", "list", "-w", str(tmp_path)], env=env)

    assert result.exit_code == 0
    assert "good-skill\tA working skill" in result.stdout
    assert "broken-scalar\tinvalid\t" in result.stdout
    assert "must be a mapping" in result.stdout


def test_skills_validate_reports_invalid_count(tmp_path: Path) -> None:
    runner = CliRunner()
    env = {"MINICODE_HOME": str(tmp_path / ".home")}
    skills_dir = tmp_path / ".minicode-py" / "skills"
    write_skill(skills_dir, "good-skill", "A working skill", "demo", "Body.")
    write_raw_skill(skills_dir, "broken", "no frontmatter\n")

    result = runner.invoke(app, ["skills", "validate", "-w", str(tmp_path)], env=env)

    assert result.exit_code == 0
    assert "Validated 1 skills" in result.stdout
    assert "Found 1 invalid skills" in result.stdout
