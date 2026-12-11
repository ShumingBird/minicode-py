import subprocess
import sys
from pathlib import Path

import pytest

from minicode_py.models import ToolCall, ToolStatus
from minicode_py.permissions import PermissionEngine
from minicode_py.tools.base import ToolContext, ToolRegistry
from minicode_py.tools.files import (
    ListFilesTool,
    ReadFileTool,
    ReplaceTextTool,
    SearchTextTool,
    WriteFileTool,
)
from minicode_py.tools.shell import RunCommandTool
from minicode_py.workspace import WorkspaceBoundary


def make_context(tmp_path: Path, *, approve: bool = False) -> ToolContext:
    async def approver(_request: object) -> bool:
        return approve

    workspace = WorkspaceBoundary(tmp_path)
    return ToolContext(
        workspace=workspace,
        permissions=PermissionEngine(workspace),
        data_dir=tmp_path / ".data",
        approver=approver,
    )


@pytest.mark.asyncio
async def test_registry_rejects_invalid_arguments(tmp_path: Path) -> None:
    registry = ToolRegistry([ReadFileTool()])

    result = await registry.execute(
        ToolCall(id="1", name="read_file", arguments={}), make_context(tmp_path)
    )

    assert result.status is ToolStatus.ERROR
    assert result.metadata["code"] == "validation_error"


@pytest.mark.asyncio
async def test_file_tools_read_search_replace_and_list(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("value = 1\n", encoding="utf-8")
    registry = ToolRegistry([ListFilesTool(), ReadFileTool(), ReplaceTextTool()])
    context = make_context(tmp_path, approve=True)

    listed = await registry.execute(
        ToolCall(id="1", name="list_files", arguments={"path": "src"}), context
    )
    read = await registry.execute(
        ToolCall(id="2", name="read_file", arguments={"path": "src/app.py"}), context
    )
    replaced = await registry.execute(
        ToolCall(
            id="3",
            name="replace_text",
            arguments={"path": "src/app.py", "old": "value = 1", "new": "value = 2"},
        ),
        context,
    )

    assert "src/app.py" in listed.content
    assert read.content == "value = 1\n"
    assert replaced.status is ToolStatus.SUCCESS
    assert (tmp_path / "src" / "app.py").read_text(encoding="utf-8") == "value = 2\n"
    assert replaced.metadata["diff"].startswith("---")


@pytest.mark.asyncio
async def test_write_requires_approval(tmp_path: Path) -> None:
    registry = ToolRegistry([WriteFileTool()])

    result = await registry.execute(
        ToolCall(id="1", name="write_file", arguments={"path": "new.txt", "content": "x"}),
        make_context(tmp_path, approve=False),
    )

    assert result.status is ToolStatus.WARNING
    assert result.metadata["code"] == "permission_denied"
    assert not (tmp_path / "new.txt").exists()


@pytest.mark.asyncio
async def test_shell_captures_output_and_exit_code(tmp_path: Path) -> None:
    registry = ToolRegistry([RunCommandTool()])

    result = await registry.execute(
        ToolCall(
            id="1",
            name="run_command",
            arguments={"command": "echo minicode", "timeout_seconds": 5},
        ),
        make_context(tmp_path, approve=True),
    )

    assert result.status is ToolStatus.SUCCESS
    assert "minicode" in result.content
    assert result.metadata["exit_code"] == 0


@pytest.mark.asyncio
async def test_shell_reports_nonzero_exit_code(tmp_path: Path) -> None:
    registry = ToolRegistry([RunCommandTool()])

    result = await registry.execute(
        ToolCall(
            id="1",
            name="run_command",
            arguments={"command": "exit 3", "timeout_seconds": 5},
        ),
        make_context(tmp_path, approve=True),
    )

    assert result.status is ToolStatus.ERROR
    assert result.metadata["code"] == "nonzero_exit"
    assert result.metadata["exit_code"] == 3


@pytest.mark.asyncio
async def test_shell_reports_timeout_when_a_command_exceeds_its_budget(tmp_path: Path) -> None:
    """A command running past its budget surfaces as a retryable timeout.

    The child outlives the deadline, so this exercises the kill-and-report path.
    It deliberately does not assert a tight elapsed bound: on Windows ``kill()``
    terminates the shell but the grandchild still holds the pipe, so
    ``process.wait()`` blocks until the grandchild exits. That defect lives in
    ``tools/shell.py`` and is tracked separately; asserting promptness here would
    encode a guarantee the runtime does not currently provide.
    """
    registry = ToolRegistry([RunCommandTool()])
    command = subprocess.list2cmdline([sys.executable, "-c", "import time; time.sleep(1.0)"])

    result = await registry.execute(
        ToolCall(
            id="1",
            name="run_command",
            arguments={"command": command, "timeout_seconds": 0.2},
        ),
        make_context(tmp_path, approve=True),
    )

    assert result.status is ToolStatus.ERROR
    assert result.metadata["code"] == "timeout"
    assert result.retryable is True


@pytest.mark.asyncio
async def test_shell_denies_a_command_that_is_not_approved(tmp_path: Path) -> None:
    registry = ToolRegistry([RunCommandTool()])

    result = await registry.execute(
        ToolCall(id="1", name="run_command", arguments={"command": "echo nope"}),
        make_context(tmp_path, approve=False),
    )

    assert result.status is ToolStatus.WARNING
    assert result.metadata["code"] == "permission_denied"
    assert result.content == "echo nope"


@pytest.mark.asyncio
async def test_file_tools_report_missing_binary_and_truncated_reads(tmp_path: Path) -> None:
    (tmp_path / "binary.bin").write_bytes(b"\xff\xfe")
    (tmp_path / "long.txt").write_text("abcdef", encoding="utf-8")
    context = make_context(tmp_path)
    read = ReadFileTool()

    missing = await read.invoke({"path": "missing.txt"}, context)
    binary = await read.invoke({"path": "binary.bin"}, context)
    truncated = await read.invoke({"path": "long.txt", "max_bytes": 3}, context)
    missing_list = await ListFilesTool().invoke({"path": "missing"}, context)

    assert missing.metadata["code"] == "not_found"
    assert binary.metadata["code"] == "binary_file"
    assert truncated.content == "abc"
    assert truncated.metadata["truncated"] is True
    assert missing_list.metadata["code"] == "not_found"


@pytest.mark.asyncio
async def test_read_file_truncation_does_not_break_multibyte_utf8(tmp_path: Path) -> None:
    (tmp_path / "cn.txt").write_bytes("中文内容".encode())
    context = make_context(tmp_path)
    read = ReadFileTool()

    partial = await read.invoke({"path": "cn.txt", "max_bytes": 5}, context)
    whole = await read.invoke({"path": "cn.txt", "max_bytes": 12}, context)

    assert partial.status is ToolStatus.SUCCESS
    assert partial.metadata.get("code") != "binary_file"
    assert partial.metadata["truncated"] is True
    # 5 bytes cuts the second character in half; only the complete one survives.
    assert partial.content == "中"
    assert whole.status is ToolStatus.SUCCESS
    assert whole.content == "中文内容"
    assert whole.metadata["truncated"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("original", "needle", "replacement", "expected"),
    [
        (b"line1\r\nline2\r\nline3\r\n", "line2", "LINE2", b"line1\r\nLINE2\r\nline3\r\n"),
        (b"line1\nline2\nline3\n", "line2", "LINE2", b"line1\nLINE2\nline3\n"),
        (b"a\r\nb\r\n", "a\nb", "a\nB2", b"a\r\nB2\r\n"),
    ],
    ids=["crlf", "lf", "crlf-multiline"],
)
async def test_replace_text_preserves_file_line_endings(
    tmp_path: Path, original: bytes, needle: str, replacement: str, expected: bytes
) -> None:
    target = tmp_path / "target.txt"
    target.write_bytes(original)
    context = make_context(tmp_path, approve=True)

    result = await ReplaceTextTool().invoke(
        {"path": "target.txt", "old": needle, "new": replacement}, context
    )

    assert result.status is ToolStatus.SUCCESS
    assert target.read_bytes() == expected


@pytest.mark.asyncio
async def test_replace_text_reports_unapproved_line_ending_safe_diff(tmp_path: Path) -> None:
    target = tmp_path / "crlf.txt"
    target.write_bytes(b"alpha\r\nbeta\r\n")

    result = await ReplaceTextTool().invoke(
        {"path": "crlf.txt", "old": "beta", "new": "BETA"}, make_context(tmp_path)
    )

    assert result.status is ToolStatus.WARNING
    assert result.metadata["code"] == "permission_denied"
    assert target.read_bytes() == b"alpha\r\nbeta\r\n"


@pytest.mark.asyncio
async def test_write_replace_and_search_error_paths(tmp_path: Path) -> None:
    context = make_context(tmp_path, approve=True)
    written = await WriteFileTool().invoke(
        {"path": "src/app.py", "content": "needle\nneedle\n"}, context
    )
    ambiguous = await ReplaceTextTool().invoke(
        {"path": "src/app.py", "old": "needle", "new": "changed"}, context
    )
    absent = await ReplaceTextTool().invoke(
        {"path": "src/app.py", "old": "missing", "new": "changed"}, context
    )
    missing = await ReplaceTextTool().invoke(
        {"path": "src/missing.py", "old": "x", "new": "y"}, context
    )
    searched = await SearchTextTool().invoke(
        {"path": "src", "query": "needle", "max_results": 1}, context
    )

    assert written.status is ToolStatus.SUCCESS
    assert ambiguous.metadata["code"] == "ambiguous_edit"
    assert absent.metadata["code"] == "text_not_found"
    assert missing.metadata["code"] == "not_found"
    assert "src/app.py:1:needle" in searched.content
    assert searched.metadata["truncated"] is True
