"""Supervisor nodes. Each returns a PARTIAL state update; none mutates state."""

from __future__ import annotations

import asyncio
from collections.abc import Mapping
from typing import Literal

from langgraph.types import Send
from pydantic import BaseModel

from emap.agents import Worker
from emap.config import Settings
from emap.domain import AgentName, Plan, Report, ResearchResult, TaskStatus
from emap.llm import ChatModel, Message
from emap.orchestration.scheduling import failed_result, ready_tasks, settle
from emap.orchestration.state import SupervisorState, WorkerInput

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
    def __init__(
        self, llm: ChatModel, workers: Mapping[AgentName, Worker], settings: Settings
    ) -> None:
        self._llm = llm
        self._workers = workers
        self._settings = settings
        # Hard cap on simultaneous workers across the whole graph.
        self._slots = asyncio.Semaphore(settings.max_concurrency)

    async def plan(self, state: SupervisorState) -> SupervisorState:
        plan = await self._llm.generate_structured(
            [
                Message(role="system", content=PLAN_SYSTEM),
                Message(role="user", content=state["request"]),
            ],
            Plan,
        )
        return {"plan": plan}

    def route(self, state: SupervisorState) -> list[Send] | Literal["finalize"]:
        """Deterministic dispatch: one Send per ready task -> they run in the same superstep."""
        ready = ready_tasks(state["plan"], state.get("results", {}))
        if not ready:
            return "finalize"
        return [Send("worker", WorkerInput(task=task)) for task in ready]

    async def worker(self, payload: WorkerInput) -> SupervisorState:
        task = payload["task"]
        worker = self._workers.get(task.agent)
        if worker is None:
            return {
                "results": {
                    task.id: failed_result(task, f"agent {task.agent.value!r} not implemented yet")
                }
            }
        async with self._slots:
            try:
                result = await asyncio.wait_for(worker.run(task), self._settings.task_timeout_s)
            except TimeoutError:
                result = failed_result(task, f"timed out after {self._settings.task_timeout_s}s")
            except Exception as exc:  # contract says workers never raise; stay safe anyway
                result = failed_result(task, f"{type(exc).__name__}: {exc}")
        return {"results": {task.id: result}}

    def collect(self, state: SupervisorState) -> SupervisorState:
        """Barrier: runs once per wave, after ALL parallel workers finished.
        Closes out tasks that can never run (failed dependency, budget)."""
        extra = settle(state["plan"], state.get("results", {}), self._settings.token_budget)
        return {"results": extra}

    async def finalize(self, state: SupervisorState) -> SupervisorState:
        results = state.get("results", {})
        failed = tuple(sorted(r.task_id for r in results.values() if r.status is TaskStatus.FAILED))
        evidence = [
            e.summary
            for r in results.values()
            if isinstance(r.payload, ResearchResult)
            for e in r.payload.evidence
        ]
        if evidence:
            facts = "\n".join(f"- {e}" for e in sorted(evidence))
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
