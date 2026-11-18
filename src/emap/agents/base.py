from __future__ import annotations

from typing import Protocol

from emap.domain import AgentResult, TaskSpec


class Worker(Protocol):
    """Contract every specialised agent honours: one typed task in, one typed result out.

    Implementations must not raise: failures are returned as AgentResult(FAILED).
    """

    async def run(self, task: TaskSpec) -> AgentResult: ...
