from collections.abc import Sequence

from pydantic import BaseModel

from emap.llm import FakeChatModel, Message, TransientLLMError
from emap.llm.base import T


class Crash(BaseException):
    """Simulates the process dying: BaseException, so no `except Exception` swallows it."""


class FlakyChatModel:
    """Fails with `error` for the first `failures` calls, then delegates to a fake."""

    def __init__(self, inner: FakeChatModel, failures: int, error: Exception | None = None) -> None:
        self.inner = inner
        self.remaining = failures
        self.error = error or TransientLLMError("429")
        self.attempts = 0

    async def generate_structured(self, messages: Sequence[Message], schema: type[T]) -> T:
        self.attempts += 1
        if self.remaining > 0:
            self.remaining -= 1
            raise self.error
        return await self.inner.generate_structured(messages, schema)


class CrashOn:
    """Raises Crash when asked for `schema`; otherwise delegates."""

    def __init__(self, inner: FakeChatModel, schema: type[BaseModel]) -> None:
        self.inner, self.schema = inner, schema

    async def generate_structured(self, messages: Sequence[Message], schema: type[T]) -> T:
        if schema is self.schema:
            raise Crash()
        return await self.inner.generate_structured(messages, schema)


class MeteredChatModel:
    """Delegates to a fake and records `tokens` input tokens per call, like a real adapter."""

    def __init__(self, inner: FakeChatModel, tokens: int) -> None:
        self.inner, self.tokens = inner, tokens

    async def generate_structured(self, messages: Sequence[Message], schema: type[T]) -> T:
        from emap.llm import record

        record(self.tokens, 0)
        return await self.inner.generate_structured(messages, schema)
