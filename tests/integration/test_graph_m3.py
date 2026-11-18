"""M3: parallel fan-out, dependency waves, partial failure, timeout, budget."""

import asyncio
from collections.abc import Sequence
from typing import Any

from emap.config import Settings
from emap.domain import (
    AgentName,
    AgentResult,
    Evidence,
    Plan,
    ResearchResult,
    TaskSpec,
    TaskStatus,
    Usage,
)
from emap.llm import FakeChatModel
from emap.orchestration.graph import build_graph
from emap.orchestration.nodes import FinalSummary


class StubWorker:
    """Records concurrency and ordering; behaviour is configurable per task id."""

    def __init__(self, delay: float = 0.05, fail: set[str] | None = None, tokens: int = 0) -> None:
        self.delay, self.fail, self.tokens = delay, fail or set(), tokens
        self.in_flight = 0
        self.max_in_flight = 0
        self.log: list[tuple[str, str]] = []

    async def run(self, task: TaskSpec, upstream: Sequence[AgentResult] = ()) -> AgentResult:
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        self.log.append(("start", task.id))
        await asyncio.sleep(self.delay)
        self.in_flight -= 1
        self.log.append(("end", task.id))
        if task.id in self.fail:
            return AgentResult(
                task_id=task.id, agent=task.agent, status=TaskStatus.FAILED, error="boom"
            )
        return AgentResult(
            task_id=task.id,
            agent=task.agent,
            status=TaskStatus.SUCCEEDED,
            payload=ResearchResult(
                evidence=(Evidence(id=f"e-{task.id}", summary=f"fact {task.id}"),)
            ),
            usage=Usage(input_tokens=self.tokens),
        )


def t(id_: str, *deps: str) -> TaskSpec:
    return TaskSpec(id=id_, agent=AgentName.RESEARCH, goal=id_, depends_on=deps)


async def run(tasks: tuple[TaskSpec, ...], worker: StubWorker, **settings: Any) -> dict:  # type: ignore[type-arg]
    llm = FakeChatModel()
    llm.enqueue(Plan(tasks=tasks))
    llm.enqueue(FinalSummary(summary="done"))
    graph = build_graph(
        llm,
        {AgentName.RESEARCH: worker},
        Settings(_env_file=None, **settings),
    )
    return await graph.ainvoke({"request": "q"})  # type: ignore[no-any-return,unused-ignore]


async def test_independent_tasks_run_concurrently_and_results_merge() -> None:
    worker = StubWorker()
    out = await run((t("a"), t("b"), t("c")), worker)
    assert worker.max_in_flight == 3
    assert set(out["results"]) == {"a", "b", "c"}  # reducer kept every parallel write


async def test_dependencies_run_in_waves() -> None:
    worker = StubWorker()
    await run((t("a"), t("b"), t("c", "a", "b"), t("d", "c")), worker)
    pos = {event: i for i, event in enumerate(worker.log)}
    assert pos[("start", "c")] > max(pos[("end", "a")], pos[("end", "b")])
    assert pos[("start", "d")] > pos[("end", "c")]
    assert worker.max_in_flight == 2  # a and b together, then c, then d


async def test_max_concurrency_caps_parallelism() -> None:
    worker = StubWorker()
    await run((t("a"), t("b"), t("c"), t("d")), worker, max_concurrency=2)
    assert worker.max_in_flight == 2


async def test_partial_failure_cascades_only_to_dependents() -> None:
    worker = StubWorker(fail={"a"})
    out = await run((t("a"), t("b"), t("c", "a"), t("d", "b")), worker)
    report = out["report"]
    assert report.failed_tasks == ("a", "c")
    assert out["results"]["d"].status is TaskStatus.SUCCEEDED
    assert "dependency failed" in (out["results"]["c"].error or "")
    assert ("start", "c") not in worker.log  # a dead branch never executes


async def test_task_timeout_becomes_failed_result() -> None:
    out = await run((t("a"),), StubWorker(delay=0.5), task_timeout_s=0.05)
    assert out["results"]["a"].status is TaskStatus.FAILED
    assert "timed out" in (out["results"]["a"].error or "")


async def test_token_budget_stops_later_waves() -> None:
    worker = StubWorker(tokens=100)
    out = await run((t("a"), t("b", "a"), t("c", "b")), worker, token_budget=150)
    assert out["results"]["b"].status is TaskStatus.SUCCEEDED  # wave 2 started under budget
    assert "budget" in (out["results"]["c"].error or "")
    assert ("start", "c") not in worker.log
