"""M5: resilience (retry), durability (resume after crash), observability, fallback."""

import logging
from pathlib import Path

import pytest
from langchain_core.runnables import RunnableConfig
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from emap.config import Settings
from emap.domain import (
    AgentName,
    AnalysisResult,
    Claim,
    Evidence,
    Plan,
    ResearchResult,
    ReviewResult,
    TaskSpec,
    Verdict,
)
from emap.llm import FakeChatModel, RetryingChatModel, RetryPolicy
from emap.orchestration.graph import build_graph, default_workers
from emap.orchestration.nodes import FinalSummary
from emap.persistence import open_checkpointer
from emap.tools import FakeSearchTool, SearchHit
from tests.fakes import Crash, CrashOn, FlakyChatModel

PLAN = Plan(
    tasks=(
        TaskSpec(id="r", agent=AgentName.RESEARCH, goal="collect"),
        TaskSpec(id="a", agent=AgentName.ANALYSIS, goal="analyze", depends_on=("r",)),
        TaskSpec(id="v", agent=AgentName.REVIEWER, goal="review", depends_on=("a",)),
    )
)
HIT = SearchHit(title="t", url="u", snippet="s")


def research() -> ResearchResult:
    return ResearchResult(evidence=(Evidence(id="e1", summary="fact"),))


def analysis() -> AnalysisResult:
    return AnalysisResult(claims=(Claim(statement="claim", evidence_ids=("e1",)),))


async def test_run_survives_transient_llm_errors_via_retry_decorator() -> None:
    fake = FakeChatModel()
    for item in (PLAN, research(), analysis(), ReviewResult(verdict=Verdict.APPROVED)):
        fake.enqueue(item)
    fake.enqueue(FinalSummary(summary="done"))
    flaky = FlakyChatModel(fake, failures=2)  # first two calls hit a 429

    async def no_sleep(_: float) -> None:
        return None

    llm = RetryingChatModel(flaky, RetryPolicy(max_attempts=3), no_sleep)
    out = await build_graph(llm, default_workers(llm, FakeSearchTool([HIT]))).ainvoke(
        {"request": "q"}
    )

    assert out["report"].approved is True
    assert flaky.attempts == 7  # 5 real calls + 2 retried failures


async def test_summary_failure_degrades_gracefully_instead_of_losing_the_run() -> None:
    llm = FakeChatModel()
    for item in (PLAN, research(), analysis(), ReviewResult(verdict=Verdict.APPROVED)):
        llm.enqueue(item)  # no FinalSummary scripted -> summary generation fails

    out = await build_graph(llm, default_workers(llm, FakeSearchTool([HIT]))).ainvoke(
        {"request": "q"}
    )

    assert "unavailable" in out["report"].summary
    assert [c.statement for c in out["report"].claims] == ["claim"]  # findings preserved


async def test_resume_after_crash_does_not_repeat_completed_work(tmp_path: Path) -> None:
    url = f"sqlite:///{tmp_path / 'ckpt.db'}"
    config: RunnableConfig = {"configurable": {"thread_id": "run-42"}}

    # --- process 1: plan + research complete, then the process dies during analysis ---
    llm1 = FakeChatModel()
    llm1.enqueue(PLAN)
    llm1.enqueue(research())
    search1 = FakeSearchTool([HIT])
    async with open_checkpointer(url) as saver:
        graph1 = build_graph(
            CrashOn(llm1, AnalysisResult),
            default_workers(CrashOn(llm1, AnalysisResult), search1),
            checkpointer=saver,
        )
        with pytest.raises(Crash):
            await graph1.ainvoke({"request": "q"}, config)
    assert search1.queries == ["collect"]

    # --- process 2: brand-new objects, same database, resume the same thread ---
    llm2 = FakeChatModel()
    for item in (analysis(), ReviewResult(verdict=Verdict.APPROVED)):
        llm2.enqueue(item)
    llm2.enqueue(FinalSummary(summary="resumed"))
    search2 = FakeSearchTool([HIT])
    async with open_checkpointer(url) as saver:
        graph2 = build_graph(llm2, default_workers(llm2, search2), checkpointer=saver)
        out = await graph2.ainvoke(None, config)

    assert out["report"].summary == "resumed"
    assert out["report"].approved is True
    assert search2.queries == []  # research was NOT repeated
    asked = {schema for _, schema in llm2.calls}
    assert Plan not in asked and ResearchResult not in asked  # nor planning


async def test_spans_and_logs_carry_ids_and_metrics_but_no_content(
    caplog: pytest.LogCaptureFixture,
) -> None:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    llm = FakeChatModel()
    for item in (PLAN, research(), analysis(), ReviewResult(verdict=Verdict.APPROVED)):
        llm.enqueue(item)
    llm.enqueue(FinalSummary(summary="done"))
    graph = build_graph(
        llm,
        default_workers(llm, FakeSearchTool([HIT])),
        Settings(_env_file=None),
        tracer=provider.get_tracer("test"),
    )
    config: RunnableConfig = {"configurable": {"thread_id": "run-7"}}

    with caplog.at_level(logging.INFO, logger="emap.orchestration"):
        await graph.ainvoke({"request": "super secret request"}, config)

    spans = exporter.get_finished_spans()
    attrs = [dict(s.attributes or {}) for s in spans]
    assert sorted(str(a["emap.task_id"]) for a in attrs) == ["a", "r", "v"]
    assert all(a["emap.run_id"] == "run-7" for a in attrs)
    everything = " ".join(str(dict(s.attributes or {})) for s in spans) + caplog.text
    assert "super secret request" not in everything and "collect" not in everything
    assert any(getattr(r, "fields", {}).get("task_id") == "a" for r in caplog.records)
