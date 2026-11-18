from __future__ import annotations

import time

from emap.agents.research.prompts import build_messages
from emap.domain import AgentName, AgentResult, ResearchResult, TaskSpec, TaskStatus, Usage
from emap.llm import ChatModel
from emap.tools import SearchTool


class ResearchAgent:
    """Gathers evidence for one task. Never raises: failures become AgentResult(FAILED)."""

    def __init__(self, llm: ChatModel, search: SearchTool) -> None:
        self._llm = llm
        self._search = search

    async def run(self, task: TaskSpec) -> AgentResult:
        started = time.perf_counter()
        try:
            hits = await self._search.search(task.goal)
            payload = await self._llm.generate_structured(
                build_messages(task, hits), ResearchResult
            )
        except Exception as exc:  # boundary: one failing task must not kill the run
            return AgentResult(
                task_id=task.id,
                agent=AgentName.RESEARCH,
                status=TaskStatus.FAILED,
                error=f"{type(exc).__name__}: {exc}",
                usage=Usage(duration_s=time.perf_counter() - started),
            )
        return AgentResult(
            task_id=task.id,
            agent=AgentName.RESEARCH,
            status=TaskStatus.SUCCEEDED,
            payload=payload,
            usage=Usage(duration_s=time.perf_counter() - started),
        )
