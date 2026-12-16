"""Supervisor nodes. Each returns a PARTIAL state update; none mutates state."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from typing import Literal

from langchain_core.runnables import RunnableConfig
from langgraph.types import Send
from opentelemetry import trace
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel

from emap.agents import Worker
from emap.config import Settings
from emap.domain import (
    AgentName,
    AgentResult,
    AnalysisResult,
    Claim,
    Finding,
    Plan,
    Report,
    ResearchResult,
    ReviewResult,
    TaskSpec,
    TaskStatus,
    Usage,
    Verdict,
)
from emap.llm import ChatModel, Message, measure
from emap.observability import log_event
from emap.orchestration.revision import current_tasks, revise
from emap.orchestration.scheduling import (
    failed_result,
    ready_tasks,
    settle,
    tokens_used,
    upstream_results,
)
from emap.orchestration.state import SupervisorState, WorkerInput

PLAN_SYSTEM = (
    "You are the Supervisor. Decompose the user's request into a plan of tasks. "
    "Each task has a unique id, an agent (research|analysis|reviewer), a goal, "
    "optional depends_on ids and acceptance criteria. Typical shape: independent research "
    "tasks, then an analysis task depending on them, then a reviewer task depending on the "
    "analysis."
)
SUMMARY_SYSTEM = "Write a concise factual summary of the findings. Do not invent facts."


logger = logging.getLogger("emap.orchestration")


class FinalSummary(BaseModel):
    """Schema the LLM fills in at finalize."""

    summary: str


class SupervisorNodes:
    def __init__(
        self,
        llm: ChatModel,
        workers: Mapping[AgentName, Worker],
        settings: Settings,
        tracer: trace.Tracer | None = None,
    ) -> None:
        self._tracer = tracer or trace.get_tracer("emap")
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

    # --- routing (deterministic) -------------------------------------------------

    def _dispatch(self, state: SupervisorState) -> list[Send]:
        """One Send per ready task -> they all run in the same superstep."""
        plan, results = state["plan"], state.get("results", {})
        return [
            Send("worker", WorkerInput(task=t, upstream=upstream_results(plan, t, results)))
            for t in ready_tasks(plan, results)
        ]

    def route_to_evaluate(self, state: SupervisorState) -> list[Send] | Literal["evaluate"]:
        return self._dispatch(state) or "evaluate"

    def route_to_finalize(self, state: SupervisorState) -> list[Send] | Literal["finalize"]:
        return self._dispatch(state) or "finalize"

    # --- workers -----------------------------------------------------------------

    async def worker(self, payload: WorkerInput, config: RunnableConfig) -> SupervisorState:
        task = payload["task"]
        run_id = str(config.get("configurable", {}).get("thread_id", ""))
        # Telemetry carries ids and metrics only, never goals/prompts/payloads (PII policy).
        with self._tracer.start_as_current_span("agent.task") as span:
            span.set_attribute("emap.run_id", run_id)
            span.set_attribute("emap.task_id", task.id)
            span.set_attribute("emap.agent", task.agent.value)
            result = await self._execute(task, payload["upstream"])
            span.set_attribute("emap.status", result.status.value)
            span.set_attribute(
                "emap.tokens", result.usage.input_tokens + result.usage.output_tokens
            )
            span.set_attribute("emap.duration_s", result.usage.duration_s)
            if result.status is TaskStatus.FAILED:
                span.set_status(Status(StatusCode.ERROR, (result.error or "")[:200]))
        log_event(
            logger,
            "task_finished",
            run_id=run_id,
            task_id=task.id,
            agent=task.agent.value,
            status=result.status.value,
            duration_s=round(result.usage.duration_s, 3),
            # Only the exception class name: the message may echo prompts or model output.
            error_type=(result.error or "").split(":", 1)[0][:60] or None,
        )
        return {"results": {task.id: result}}

    async def _execute(self, task: TaskSpec, upstream: tuple[AgentResult, ...]) -> AgentResult:
        """Run the worker inside a usage-metering scope and fold the tokens into its result."""
        with measure() as meter:
            result = await self._run_worker(task, upstream)
        if meter.total == 0:
            return result
        used = result.usage
        return result.model_copy(
            update={
                "usage": Usage(
                    input_tokens=used.input_tokens + meter.input_tokens,
                    output_tokens=used.output_tokens + meter.output_tokens,
                    duration_s=used.duration_s,
                )
            }
        )

    async def _run_worker(self, task: TaskSpec, upstream: tuple[AgentResult, ...]) -> AgentResult:
        worker = self._workers.get(task.agent)
        if worker is None:
            return failed_result(task, f"agent {task.agent.value!r} not implemented yet")
        async with self._slots:
            try:
                return await asyncio.wait_for(
                    worker.run(task, upstream), self._settings.task_timeout_s
                )
            except TimeoutError:
                return failed_result(task, f"timed out after {self._settings.task_timeout_s}s")
            except Exception as exc:  # contract says workers never raise; stay safe anyway
                return failed_result(task, f"{type(exc).__name__}: {exc}")

    def collect(self, state: SupervisorState) -> SupervisorState:
        """Barrier: runs once per wave, after ALL parallel workers finished.
        Closes out tasks that can never run (failed dependency, budget)."""
        extra = settle(state["plan"], state.get("results", {}), self._settings.token_budget)
        return {"results": extra}

    def evaluate(self, state: SupervisorState) -> SupervisorState:
        """Revision gate. Pure rules over the Reviewer's structured verdict: bounded by
        max_iterations and the token budget, so the loop always terminates."""
        iteration = state.get("iteration", 0)
        results = state.get("results", {})
        if iteration >= self._settings.max_iterations:
            return {}
        if tokens_used(results) > self._settings.token_budget:
            return {}
        revised = revise(state["plan"], results, iteration)
        if revised is None:
            return {}
        log_event(logger, "revision_started", iteration=iteration + 1)
        return {"plan": revised, "iteration": iteration + 1}

    # --- final report ------------------------------------------------------------

    async def finalize(self, state: SupervisorState) -> SupervisorState:
        results = state.get("results", {})
        current = current_tasks(state["plan"])  # ignore superseded (stale) attempts
        mine = [results[t.id] for t in current if t.id in results]

        failed = tuple(sorted(r.task_id for r in mine if r.status is TaskStatus.FAILED))
        claims: list[Claim] = []
        evidence: list[str] = []
        findings: list[Finding] = []
        verdicts: list[Verdict] = []
        for r in mine:
            if isinstance(r.payload, AnalysisResult):
                claims.extend(r.payload.claims)
            elif isinstance(r.payload, ResearchResult):
                evidence.extend(e.summary for e in r.payload.evidence)
            elif isinstance(r.payload, ReviewResult):
                findings.extend(r.payload.findings)
                verdicts.append(r.payload.verdict)

        facts = [c.statement for c in claims] or evidence
        if facts:
            body = "\n".join(f"- {f}" for f in sorted(facts))
            try:
                summary = (
                    await self._llm.generate_structured(
                        [
                            Message(role="system", content=SUMMARY_SYSTEM),
                            Message(role="user", content=body),
                        ],
                        FinalSummary,
                    )
                ).summary
            except Exception as exc:  # the findings are already safe: do not lose the run
                log_event(logger, "summary_failed", error=type(exc).__name__)
                summary = "Summary unavailable (generation failed); see claims and open issues."
        else:
            summary = "No evidence could be collected."

        return {
            "report": Report(
                request=state["request"],
                summary=summary,
                claims=tuple(claims),
                open_issues=tuple(findings),
                failed_tasks=failed,
                iterations=state.get("iteration", 0),
                approved=(all(v is Verdict.APPROVED for v in verdicts) if verdicts else None),
            )
        }
