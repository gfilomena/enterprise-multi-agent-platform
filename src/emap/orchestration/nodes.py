"""Supervisor nodes. Each returns a PARTIAL state update; none mutates state."""

from __future__ import annotations

from pydantic import BaseModel

from emap.agents.research import ResearchAgent
from emap.domain import (
    AgentName,
    AgentResult,
    Plan,
    Report,
    ResearchResult,
    TaskStatus,
)
from emap.llm import ChatModel, Message
from emap.orchestration.state import SupervisorState

PLAN_SYSTEM = (
    "You are the Supervisor. Decompose the user's request into a plan of tasks. "
    "Each task has a unique id, an agent (research|analysis|reviewer), a goal, "
    "optional depends_on ids and acceptance criteria."
)
SUMMARY_SYSTEM = "Write a concise factual summary of the evidence collected. Do not invent facts."


class FinalSummary(BaseModel):
    """Schema the LLM fills in at finalize."""

    summary: str


class SupervisorNodes:
    def __init__(self, llm: ChatModel, research: ResearchAgent) -> None:
        self._llm = llm
        self._research = research

    async def plan(self, state: SupervisorState) -> SupervisorState:
        plan = await self._llm.generate_structured(
            [
                Message(role="system", content=PLAN_SYSTEM),
                Message(role="user", content=state["request"]),
            ],
            Plan,
        )
        return {"plan": plan}

    async def research(self, state: SupervisorState) -> SupervisorState:
        """M2: sequential, plan order, dependencies ignored. M3 replaces this with
        a dispatch node that fans out ready tasks in parallel via Send."""
        results: dict[str, AgentResult] = {}
        for task in state["plan"].tasks:
            if task.agent is AgentName.RESEARCH:
                results[task.id] = await self._research.run(task)
            else:
                results[task.id] = AgentResult(
                    task_id=task.id,
                    agent=task.agent,
                    status=TaskStatus.FAILED,
                    error=f"agent {task.agent.value!r} not implemented yet",
                )
        return {"results": results}

    async def finalize(self, state: SupervisorState) -> SupervisorState:
        results = state["results"]
        failed = tuple(sorted(r.task_id for r in results.values() if r.status is TaskStatus.FAILED))
        evidence = [
            e.summary
            for r in results.values()
            if isinstance(r.payload, ResearchResult)
            for e in r.payload.evidence
        ]
        if evidence:
            facts = "\n".join(f"- {e}" for e in evidence)
            summary = (
                await self._llm.generate_structured(
                    [
                        Message(role="system", content=SUMMARY_SYSTEM),
                        Message(role="user", content=facts),
                    ],
                    FinalSummary,
                )
            ).summary
        else:
            summary = "No evidence could be collected."
        return {"report": Report(request=state["request"], summary=summary, failed_tasks=failed)}
