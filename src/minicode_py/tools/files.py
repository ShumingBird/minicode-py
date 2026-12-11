from __future__ import annotations

import codecs
import difflib

from pydantic import BaseModel, Field

from minicode_py.models import ToolResult
from minicode_py.permissions import ActionKind, ActionRequest
from minicode_py.tools.base import BaseTool, ToolContext


def _diff(path: str, before: str, after: str) -> str:
    return "".join(
        difflib.unified_diff(
            before.splitlines(keepends=True),
            after.splitlines(keepends=True),
            fromfile=f"a/{path}",
            tofile=f"b/{path}",
        )
    )


def _normalize_newlines(text: str) -> str:
    return text.replace("\r\n", "\n")


def _match_line_endings(source: str, old: str, new: str) -> tuple[str, str]:
    """Align caller-supplied text with the file's dominant line ending.

    Callers usually write ``\\n`` in tool arguments even when the target file uses
    CRLF.  Rewriting the whole file just to match them would corrupt every other
    line, so the needle and the replacement are converted to the file's own
    convention instead.
    """
    crlf = source.count("\r\n")
    lf = source.count("\n") - crlf
    if crlf <= lf:
        return _normalize_newlines(old), _normalize_newlines(new)
    return (
        _normalize_newlines(old).replace("\n", "\r\n"),
        _normalize_newlines(new).replace("\n", "\r\n"),
    )


class PathArgs(BaseModel):
    path: str


class ListFilesArgs(PathArgs):
    path: str = "."
    max_results: int = Field(default=500, ge=1, le=5000)


class ListFilesTool(BaseTool):
    name = "list_files"
    description = "List files recursively inside the workspace."
    args_model = ListFilesArgs

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = ListFilesArgs.model_validate(arguments)
        root = context.workspace.resolve(args.path)
        if not root.exists():
            return ToolResult.error(
                f"Path does not exist: {args.path}",
                code="not_found",
                next_actions=["List a parent directory or correct the path"],
            )
        paths = [path for path in root.rglob("*") if path.is_file()]
        relative = [context.workspace.relative(path) for path in sorted(paths)[: args.max_results]]
        return ToolResult.success(
            f"Listed {len(relative)} files",
            content="\n".join(relative),
            metadata={"truncated": len(paths) > args.max_results},
        )


class ReadFileArgs(PathArgs):
    max_bytes: int = Field(default=200_000, ge=1, le=2_000_000)


class ReadFileTool(BaseTool):
    name = "read_file"
    description = "Read a UTF-8 text file inside the workspace."
    args_model = ReadFileArgs

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = ReadFileArgs.model_validate(arguments)
        path = context.workspace.resolve(args.path)
        if not path.is_file():
            return ToolResult.error(
                f"File does not exist: {args.path}",
                code="not_found",
                next_actions=["Search for the file and retry"],
            )
        data = path.read_bytes()
        size_bytes = len(data)
        if size_bytes > args.max_bytes:
            data = data[: args.max_bytes]
            truncated = True
        else:
            truncated = False
        try:
            # A byte budget can split a multi-byte character.  Incremental decoding with
            # final=False holds an incomplete tail sequence back instead of rejecting the
            # whole file, while genuinely invalid bytes still raise.
            content = codecs.getincrementaldecoder("utf-8")().decode(data, final=not truncated)
        except UnicodeDecodeError:
            return ToolResult.error(
                f"File is not UTF-8 text: {args.path}",
                code="binary_file",
                retryable=False,
            )
        return ToolResult.success(
            f"Read {args.path}",
            content=content.replace("\r\n", "\n"),
            metadata={"truncated": truncated, "size_bytes": size_bytes},
        )


class WriteFileArgs(PathArgs):
    content: str


class WriteFileTool(BaseTool):
    name = "write_file"
    description = "Write a complete UTF-8 file after permission approval."
    args_model = WriteFileArgs
    mutating = True

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = WriteFileArgs.model_validate(arguments)
        path = context.workspace.resolve(args.path)
        before = path.read_text(encoding="utf-8") if path.exists() else ""
        diff = _diff(args.path, before, args.content)
        approved = await context.authorize(
            ActionRequest(kind=ActionKind.WRITE, target=args.path, reason=diff)
        )
        if not approved:
            return ToolResult.warning(
                f"Write was not approved: {args.path}",
                code="permission_denied",
                content=diff,
                next_actions=["Ask the user to approve the proposed diff"],
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            stream.write(args.content)
        relative = context.workspace.relative(path)
        return ToolResult.success(
            f"Wrote {relative}",
            artifacts=[relative],
            metadata={"diff": diff},
        )


class ReplaceTextArgs(PathArgs):
    old: str = Field(min_length=1)
    new: str
    replace_all: bool = False


class ReplaceTextTool(BaseTool):
    name = "replace_text"
    description = "Replace exact text in a UTF-8 file after showing a diff."
    args_model = ReplaceTextArgs
    mutating = True

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = ReplaceTextArgs.model_validate(arguments)
        path = context.workspace.resolve(args.path)
        if not path.is_file():
            return ToolResult.error(
                f"File does not exist: {args.path}",
                code="not_found",
                next_actions=["Search for the correct file"],
            )
        # newline="" keeps the exact line endings of the file so that an edit never
        # rewrites unrelated lines (CRLF -> LF) behind the user's back.
        with path.open("r", encoding="utf-8", newline="") as stream:
            before = stream.read()
        old, new = _match_line_endings(before, args.old, args.new)
        occurrences = before.count(old)
        if occurrences == 0:
            return ToolResult.error(
                "Expected text was not found",
                code="text_not_found",
                next_actions=["Read the current file and use exact text"],
            )
        if occurrences > 1 and not args.replace_all:
            return ToolResult.error(
                f"Expected text occurs {occurrences} times",
                code="ambiguous_edit",
                next_actions=["Provide more surrounding text or set replace_all"],
            )
        after = before.replace(old, new, -1 if args.replace_all else 1)
        diff = _diff(args.path, _normalize_newlines(before), _normalize_newlines(after))
        approved = await context.authorize(
            ActionRequest(kind=ActionKind.WRITE, target=args.path, reason=diff)
        )
        if not approved:
            return ToolResult.warning(
                f"Edit was not approved: {args.path}",
                code="permission_denied",
                content=diff,
                next_actions=["Ask the user to approve the proposed diff"],
            )
        with path.open("w", encoding="utf-8", newline="") as stream:
            stream.write(after)
        relative = context.workspace.relative(path)
        return ToolResult.success(
            f"Updated {relative}",
            artifacts=[relative],
            metadata={"diff": diff, "occurrences": occurrences},
        )


class SearchTextArgs(PathArgs):
    query: str = Field(min_length=1)
    max_results: int = Field(default=100, ge=1, le=1000)


class SearchTextTool(BaseTool):
    name = "search_text"
    description = "Search UTF-8 text files in the workspace."
    args_model = SearchTextArgs

    async def run(self, arguments: BaseModel, context: ToolContext) -> ToolResult:
        args = SearchTextArgs.model_validate(arguments)
        root = context.workspace.resolve(args.path)
        results: list[str] = []
        candidates = [root] if root.is_file() else root.rglob("*")
        for path in candidates:
            if not path.is_file():
                continue
            try:
                lines = path.read_text(encoding="utf-8").splitlines()
            except (UnicodeDecodeError, OSError):
                continue
            for line_number, line in enumerate(lines, start=1):
                if args.query.casefold() in line.casefold():
                    results.append(f"{context.workspace.relative(path)}:{line_number}:{line}")
                    if len(results) >= args.max_results:
                        return ToolResult.success(
                            f"Found at least {len(results)} matches",
                            content="\n".join(results),
                            metadata={"truncated": True},
                        )
        return ToolResult.success(
            f"Found {len(results)} matches",
            content="\n".join(results),
            metadata={"truncated": False},
        )
