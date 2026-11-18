"""Retry policy and checked generation, as decorators around any ChatModel.

Two distinct failure classes, handled differently:
  * transient (rate limit, timeout, 5xx) -> exponential backoff with jitter;
  * invalid output (schema / semantic validation) -> retry WITH feedback to the model.
Permanent errors are never retried.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass

from pydantic import ValidationError

from emap.llm.base import ChatModel, Message, T


class TransientLLMError(Exception):
    """Provider-side condition that is safe to retry (rate limit, timeout, 5xx)."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 0.5
    max_delay_s: float = 8.0
    jitter: float = 0.1  # +/- fraction of the delay, avoids synchronized retry storms

    def delay(self, attempt: int, rng: Callable[[], float] = random.random) -> float:
        raw = min(self.max_delay_s, self.base_delay_s * 2 ** (attempt - 1))
        return float(raw * (1 + self.jitter * (2 * rng() - 1)))


def _summarize(error: ValidationError) -> str:
    """Field paths and messages only: never echo the (possibly hostile) input back."""
    text = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())
    return text[:500]


class RetryingChatModel:
    def __init__(
        self,
        inner: ChatModel,
        policy: RetryPolicy = RetryPolicy(),
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        rng: Callable[[], float] = random.random,
    ) -> None:
        self._inner = inner
        self._policy = policy
        self._sleep = sleep
        self._rng = rng

    async def generate_structured(self, messages: Sequence[Message], schema: type[T]) -> T:
        sent = list(messages)
        last: Exception | None = None
        for attempt in range(1, self._policy.max_attempts + 1):
            delay = 0.0
            try:
                return await self._inner.generate_structured(sent, schema)
            except TransientLLMError as exc:
                last, delay = exc, self._policy.delay(attempt, self._rng)
            except ValidationError as exc:
                last = exc
                sent = [
                    *messages,
                    Message(
                        role="user",
                        content=f"Your previous output was invalid ({_summarize(exc)}). "
                        "Return a corrected output.",
                    ),
                ]
            if attempt < self._policy.max_attempts and delay > 0:
                await self._sleep(delay)
        assert last is not None
        raise last


async def generate_checked(
    llm: ChatModel,
    messages: Sequence[Message],
    schema: type[T],
    check: Callable[[T], str | None],
    attempts: int = 2,
) -> T:
    """Generate, then run a semantic check; on rejection retry once with the reason."""
    sent = list(messages)
    problem = ""
    for _ in range(attempts):
        out = await llm.generate_structured(sent, schema)
        rejected = check(out)
        if rejected is None:
            return out
        problem = rejected
        sent = [
            *messages,
            Message(role="user", content=f"Your previous output was rejected: {problem}. Fix it."),
        ]
    raise ValueError(problem)
