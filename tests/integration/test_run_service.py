"""The composition root and real token accounting, on fakes."""

from emap.application import RunService
from emap.application.run_service import build_run_service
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
from emap.llm import FakeChatModel
from emap.orchestration.graph import build_graph, default_workers
from emap.orchestration.nodes import FinalSummary
from emap.tools import FakeSearchTool, SearchHit
from tests.fakes import MeteredChatModel

PLAN = Plan(
    tasks=(
        TaskSpec(id="r", agent=AgentName.RESEARCH, goal="collect"),
        TaskSpec(id="a", agent=AgentName.ANALYSIS, goal="analyze", depends_on=("r",)),
        TaskSpec(id="v", agent=AgentName.REVIEWER, goal="review", depends_on=("a",)),
    )
)


def script(llm: FakeChatModel) -> None:
    llm.enqueue(PLAN)
    llm.enqueue(ResearchResult(evidence=(Evidence(id="e1", summary="fact"),)))
    llm.enqueue(AnalysisResult(claims=(Claim(statement="claim", evidence_ids=("e1",)),)))
    llm.enqueue(ReviewResult(verdict=Verdict.APPROVED))
    llm.enqueue(FinalSummary(summary="done"))


async def test_run_service_runs_end_to_end_and_returns_a_run_id() -> None:
    llm = FakeChatModel()
    script(llm)
    search = FakeSearchTool([SearchHit(title="t", url="u", snippet="s")])
    service = RunService(llm, search, Settings(_env_file=None))

    result = await service.run("question", run_id="run-1")

    assert result.run_id == "run-1"
    assert result.report.approved is True and result.report.summary == "done"


async def test_worker_tokens_reach_the_budget_and_stop_later_waves() -> None:
    fake = FakeChatModel()
    script(fake)
    llm = MeteredChatModel(fake, tokens=100)  # every LLM call "costs" 100 tokens
    graph = build_graph(
        llm,
        default_workers(llm, FakeSearchTool([SearchHit(title="t", url="u", snippet="s")])),
        Settings(_env_file=None, token_budget=150),
    )

    out = await graph.ainvoke({"request": "q"})

    assert out["results"]["r"].usage.input_tokens == 100  # metered, no longer always 0
    assert out["results"]["a"].usage.input_tokens == 100
    assert "budget" in (out["results"]["v"].error or "")  # 200 > 150 after wave 2
    assert out["report"].failed_tasks == ("v",)


def test_build_run_service_wires_the_real_stack_without_calling_the_api() -> None:
    service = build_run_service(
        Settings(_env_file=None, llm_provider="anthropic", llm_api_key="sk-ant-test")
    )
    assert isinstance(service, RunService)


async def test_demo_provider_runs_the_whole_graph_for_free() -> None:
    service = build_run_service(Settings(_env_file=None, llm_provider="demo"))

    result = await service.run("What are open-weight models?")

    report = result.report
    assert report.approved is True and report.failed_tasks == ()
    assert "DEMO" in report.summary and len(report.claims) == 2  # one claim per research task
    assert all(c.evidence_ids for c in report.claims)


def test_demo_is_the_default_provider_so_nothing_is_billed_by_accident() -> None:
    assert Settings(_env_file=None).llm_provider == "demo"
