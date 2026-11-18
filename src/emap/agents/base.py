from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from emap.domain import AgentResult, TaskSpec


class Worker(Protocol):
    """Contract every specialised agent honours: a typed task plus the results of its
    upstream tasks in, one typed result out. Implementations must not raise: failures
    are returned as AgentResult(FAILED).
    """

    async def run(self, task: TaskSpec, upstream: Sequence[AgentResult]) -> AgentResult: ...
