from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from openai import APIConnectionError, APIStatusError

from minicode_py.models import ChatMessage, MessageRole, ProviderRequest, ToolDefinition
from minicode_py.providers.base import ProviderError
from minicode_py.providers.openai_compatible import OpenAICompatibleProvider


class FakeCompletions:
    def __init__(self, result: object) -> None:
        self.result = result
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> object:
        self.calls.append(kwargs)
        if isinstance(self.result, Exception):
            raise self.result
        return self.result


def provider_with_result(result: object) -> tuple[OpenAICompatibleProvider, FakeCompletions]:
    provider = OpenAICompatibleProvider(
        api_key="test-key", base_url="https://example.invalid", model="test-model"
    )
    completions = FakeCompletions(result)
    provider._client = SimpleNamespace(chat=SimpleNamespace(completions=completions))  # type: ignore[assignment]
    return provider, completions


def response(*, tool_calls: list[object] | None = None, cached_tokens: int = 0) -> object:
    message = SimpleNamespace(content="done", tool_calls=tool_calls or [])
    choice = SimpleNamespace(message=message, finish_reason="stop")
    usage = SimpleNamespace(
        prompt_tokens=10,
        completion_tokens=2,
        prompt_tokens_details=SimpleNamespace(cached_tokens=cached_tokens),
    )
    return SimpleNamespace(choices=[choice], usage=usage)


@pytest.mark.asyncio
async def test_provider_serializes_messages_tools_and_usage() -> None:
    call = SimpleNamespace(
        id="call-1",
        type="function",
        function=SimpleNamespace(name="read_file", arguments='{"path":"README.md"}'),
    )
    provider, completions = provider_with_result(response(tool_calls=[call], cached_tokens=7))
    request = ProviderRequest(
        messages=[ChatMessage(role=MessageRole.USER, content="read")],
        tools=[
            ToolDefinition(
                name="read_file",
                description="Read a file",
                input_schema={"type": "object"},
            )
        ],
    )

    reply = await provider.complete(request)

    assert reply.tool_calls[0].arguments == {"path": "README.md"}
    assert reply.usage is not None
    assert reply.usage.cached_tokens == 7
    assert completions.calls[0]["tool_choice"] == "auto"


@pytest.mark.asyncio
async def test_provider_omits_tool_fields_when_no_tools() -> None:
    provider, completions = provider_with_result(response())

    reply = await provider.complete(
        ProviderRequest(messages=[ChatMessage(role=MessageRole.USER, content="hello")], tools=[])
    )

    assert reply.content == "done"
    assert "tools" not in completions.calls[0]
    assert "tool_choice" not in completions.calls[0]


@pytest.mark.parametrize("raw", ["not-json", "[]"])
def test_provider_rejects_invalid_tool_arguments(raw: str) -> None:
    with pytest.raises(ValueError, match="tool arguments"):
        OpenAICompatibleProvider._parse_arguments(raw)


@pytest.mark.asyncio
async def test_provider_maps_connection_and_status_errors() -> None:
    request = httpx.Request("POST", "https://example.invalid/chat")
    temporary, _ = provider_with_result(APIConnectionError(request=request))
    permanent, _ = provider_with_result(
        APIStatusError(
            "unauthorized",
            response=httpx.Response(401, request=request),
            body=None,
        )
    )
    provider_request = ProviderRequest(
        messages=[ChatMessage(role=MessageRole.USER, content="hello")], tools=[]
    )

    with pytest.raises(ProviderError) as temporary_error:
        await temporary.complete(provider_request)
    with pytest.raises(ProviderError) as permanent_error:
        await permanent.complete(provider_request)

    assert temporary_error.value.retryable is True
    assert permanent_error.value.retryable is False
