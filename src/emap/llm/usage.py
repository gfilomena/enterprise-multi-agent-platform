"""Per-task token metering through a ContextVar.

The ChatModel protocol returns only the parsed model, so token usage travels on the side:
the worker node opens a `measure()` scope, adapters call `record()` after every API call,
and the node folds the total into the task's AgentResult. This is what makes the token
budget real instead of always zero.
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass


@dataclass
class UsageMeter:
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def total(self) -> int:
        return self.input_tokens + self.output_tokens


_current: ContextVar[UsageMeter | None] = ContextVar("emap_usage_meter", default=None)


@contextmanager
def measure() -> Iterator[UsageMeter]:
    meter = UsageMeter()
    token = _current.set(meter)
    try:
        yield meter
    finally:
        _current.reset(token)


def record(input_tokens: int, output_tokens: int) -> None:
    """Add usage to the active meter; a no-op outside a `measure()` scope."""
    meter = _current.get()
    if meter is not None:
        meter.input_tokens += input_tokens
        meter.output_tokens += output_tokens
