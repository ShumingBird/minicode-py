from __future__ import annotations

from datetime import UTC, datetime
from enum import StrEnum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class ToolStatus(StrEnum):
    SUCCESS = "success"
    WARNING = "warning"
    ERROR = "error"


class ToolCall(BaseModel):
    id: str
    name: str
    arguments: dict[str, Any] = Field(default_factory=dict)


class ToolResult(BaseModel):
    status: ToolStatus
    summary: str
    content: str = ""
    next_actions: list[str] = Field(default_factory=list)
    artifacts: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    retryable: bool = False

    @classmethod
    def success(
        cls,
        summary: str,
        *,
        content: str = "",
        artifacts: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        next_actions: list[str] | None = None,
    ) -> ToolResult:
        return cls(
            status=ToolStatus.SUCCESS,
            summary=summary,
            content=content,
            artifacts=artifacts or [],
            metadata=metadata or {},
            next_actions=next_actions or [],
        )

    @classmethod
    def warning(
        cls,
        summary: str,
        *,
        code: str,
        content: str = "",
        next_actions: list[str] | None = None,
        retryable: bool = True,
    ) -> ToolResult:
        return cls(
            status=ToolStatus.WARNING,
            summary=summary,
            content=content,
            metadata={"code": code},
            next_actions=next_actions or [],
            retryable=retryable,
        )

    @classmethod
    def error(
        cls,
        summary: str,
        *,
        code: str,
        content: str = "",
        next_actions: list[str] | None = None,
        retryable: bool = True,
        metadata: dict[str, Any] | None = None,
    ) -> ToolResult:
        result_metadata = {"code": code}
        result_metadata.update(metadata or {})
        return cls(
            status=ToolStatus.ERROR,
            summary=summary,
            content=content,
            metadata=result_metadata,
            next_actions=next_actions or [],
            retryable=retryable,
        )


class MessageRole(StrEnum):
    SYSTEM = "system"
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"


class ChatMessage(BaseModel):
    role: MessageRole
    content: str = ""
    tool_call_id: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    is_error: bool = False
    artifact_path: str | None = None


class ModelUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class ModelReply(BaseModel):
    content: str = ""
    tool_calls: list[ToolCall] = Field(default_factory=list)
    usage: ModelUsage | None = None
    finish_reason: str = "stop"


class ToolDefinition(BaseModel):
    name: str
    description: str
    input_schema: dict[str, Any]


class ProviderRequest(BaseModel):
    messages: list[ChatMessage]
    tools: list[ToolDefinition]
    prompt_fingerprint: str | None = None


class EventType(StrEnum):
    PROGRESS = "progress"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    FINAL = "final"
    ERROR = "error"
    APPROVAL = "approval"


class RuntimeEvent(BaseModel):
    type: EventType
    content: str = ""
    tool_call: ToolCall | None = None
    tool_result: ToolResult | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class SessionEventType(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    COMPACTION = "compaction"
    ERROR = "error"


class SessionEvent(BaseModel):
    id: str = Field(default_factory=lambda: str(uuid4()))
    type: SessionEventType
    content: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))
    metadata: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def user(cls, content: str) -> SessionEvent:
        return cls(type=SessionEventType.USER, content=content)

    @classmethod
    def assistant(cls, content: str) -> SessionEvent:
        return cls(type=SessionEventType.ASSISTANT, content=content)

    @classmethod
    def compaction(cls, content: str) -> SessionEvent:
        return cls(type=SessionEventType.COMPACTION, content=content)
