from collections.abc import Iterable

from minicode_py.models import ModelReply, ProviderRequest


class MockProvider:
    def __init__(self, replies: Iterable[ModelReply]) -> None:
        self._replies = iter(replies)
        self.requests: list[ProviderRequest] = []

    async def complete(self, request: ProviderRequest) -> ModelReply:
        self.requests.append(request)
        try:
            return next(self._replies)
        except StopIteration as exc:
            raise RuntimeError("MockProvider has no scripted reply remaining") from exc
