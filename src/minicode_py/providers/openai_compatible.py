from __future__ import annotations

import json
from typing import Any, cast

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
    OpenAIError,
    RateLimitError,
)
from openai.types.chat import ChatCompletionMessageParam, ChatCompletionToolParam

from minicode_py.models import (
    ChatMessage,
    MessageRole,
    ModelReply,
    ModelUsage,
    ProviderRequest,
    ToolCall,
)
from minicode_py.providers.base import ProviderError


class OpenAICompatibleProvider:
    def __init__(self, *, api_key: str, base_url: str, model: str) -> None:
        self._client = AsyncOpenAI(api_key=api_key, base_url=base_url)
        self.model = model

    async def complete(self, request: ProviderRequest) -> ModelReply:
        messages = [self._message_payload(message) for message in request.messages]
        tools: list[ChatCompletionToolParam] = [
            {
                "type": "function",
                "function": {
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.input_schema,
                },
            }
            for tool in request.tools
        ]
        try:
            if tools:
                response = await self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    tools=tools,
                    tool_choice="auto",
                )
            else:
                response = await self._client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                )
        except (APIConnectionError, APITimeoutError, RateLimitError) as exc:
            raise ProviderError(
                f"Provider request failed temporarily: {type(exc).__name__}", retryable=True
            ) from exc
        except APIStatusError as exc:
            raise ProviderError(
                f"Provider returned HTTP {exc.status_code}", retryable=exc.status_code >= 500
            ) from exc
        except OpenAIError as exc:
            raise ProviderError(
                f"Provider request failed: {type(exc).__name__}", retryable=False
            ) from exc
        choice = response.choices[0]
        calls = [
            ToolCall(
                id=call.id,
                name=call.function.name,
                arguments=self._parse_arguments(call.function.arguments),
            )
            for call in choice.message.tool_calls or []
            if call.type == "function"
        ]
        usage = None
        if response.usage is not None:
            details = response.usage.prompt_tokens_details
            usage = ModelUsage(
                prompt_tokens=response.usage.prompt_tokens,
                completion_tokens=response.usage.completion_tokens,
                cached_tokens=getattr(details, "cached_tokens", 0) if details is not None else 0,
            )
        return ModelReply(
            content=choice.message.content or "",
            tool_calls=calls,
            usage=usage,
            finish_reason=choice.finish_reason or "stop",
        )

    @staticmethod
    def _parse_arguments(raw: str) -> dict[str, Any]:
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError("Provider returned invalid tool arguments") from exc
        if not isinstance(parsed, dict):
            raise ValueError("Provider tool arguments must be a JSON object")
        return parsed

    @staticmethod
    def _message_payload(message: ChatMessage) -> ChatCompletionMessageParam:
        payload: dict[str, Any] = {"role": message.role.value, "content": message.content}
        if message.role is MessageRole.TOOL:
            payload["tool_call_id"] = message.tool_call_id
        if message.tool_calls:
            payload["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": json.dumps(call.arguments)},
                }
                for call in message.tool_calls
            ]
        return cast(ChatCompletionMessageParam, payload)
