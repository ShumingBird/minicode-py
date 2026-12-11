from typing import Protocol

from minicode_py.models import ModelReply, ProviderRequest


class ProviderError(RuntimeError):
    def __init__(self, message: str, *, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


class ModelProvider(Protocol):
    async def complete(self, request: ProviderRequest) -> ModelReply:
        """Return one model turn, including zero or more tool calls."""
        ...
