"""Provider-agnostic LLM interface plus a deterministic fake for tests."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Sequence
from typing import Literal, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class ChatModel(Protocol):
    """Minimal contract agents depend on: structured output only."""

    async def generate_structured(self, messages: Sequence[Message], schema: type[T]) -> T: ...


class FakeChatModel:
    """Returns scripted responses per output schema; records every call."""

    def __init__(self) -> None:
        self._script: dict[type[BaseModel], deque[BaseModel]] = defaultdict(deque)
        self.calls: list[tuple[tuple[Message, ...], type[BaseModel]]] = []

    def enqueue(self, response: BaseModel) -> None:
        self._script[type(response)].append(response)

    async def generate_structured(self, messages: Sequence[Message], schema: type[T]) -> T:
        self.calls.append((tuple(messages), schema))
        queue = self._script[schema]
        if not queue:
            raise AssertionError(f"FakeChatModel: no scripted response for {schema.__name__}")
        response = queue.popleft()
        assert isinstance(response, schema)
        return response
