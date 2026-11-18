"""M4: Analysis + Reviewer with the revision loop, on a scripted fake LLM."""

from typing import Any

from emap.config import Settings
from emap.domain import (
    AgentName,
    AnalysisResult,
    Claim,
    Evidence,
    Finding,
    Plan,
    ResearchResult,
    ReviewResult,
    Severity,
    TaskSpec,
    Verdict,
)
from emap.llm import FakeChatModel
from emap.orchestration.graph import build_graph, default_workers
from emap.orchestration.nodes import FinalSummary
from emap.tools import FakeSearchTool, SearchHit

PLAN = Plan(
    tasks=(
        TaskSpec(id="r", agent=AgentName.RESEARCH, goal="collect"),
        TaskSpec(id="a", agent=AgentName.ANALYSIS, goal="analyze", depends_on=("r",)),
        TaskSpec(id="v", agent=AgentName.REVIEWER, goal="review", depends_on=("a",)),
    )
)


def analysis(statement: str) -> AnalysisResult:
    return AnalysisResult(claims=(Claim(statement=statement, evidence_ids=("e1",)),))


def needs_revision(
    task_id: str | None, suggestion: str = "resolve the contradiction"
) -> ReviewResult:
    return ReviewResult(
        verdict=Verdict.NEEDS_REVISION,
        findings=(
            Finding(
                severity=Severity.BLOCKER,
                description="claim contradicts evidence",
                task_id=task_id,
                suggestion=suggestion,
            ),
        ),
    )


def setup(**settings: Any) -> tuple[FakeChatModel, FakeSearchTool, object]:
    llm = FakeChatModel()
    search = FakeSearchTool([SearchHit(title="t", url="u", snippet="s")])
    llm.enqueue(PLAN)
    llm.enqueue(ResearchResult(evidence=(Evidence(id="e1", summary="water boils at 100C"),)))
    llm.enqueue(FinalSummary(summary="final"))
    graph = build_graph(llm, default_workers(llm, search), Settings(_env_file=None, **settings))
    return llm, search, graph


async def test_contradiction_triggers_one_revision_then_approval() -> None:
    llm, search, graph = setup()
    llm.enqueue(analysis("water boils at 50C"))  # contradicts the evidence
    llm.enqueue(needs_revision("a"))
    llm.enqueue(analysis("water boils at 100C"))  # fixed after feedback
    llm.enqueue(ReviewResult(verdict=Verdict.APPROVED))

    out = await graph.ainvoke({"request": "boiling point?"})  # type: ignore[attr-defined]
    report = out["report"]

    assert report.iterations == 1
    assert report.approved is True
    assert [c.statement for c in report.claims] == ["water boils at 100C"]  # stale claim gone
    assert set(out["results"]) == {"r", "a", "v", "a~r1", "v~r1"}
    assert search.queries == ["collect"]  # research was reused, not repeated
    revised_prompt = next(
        m.content for call in llm.calls for m in call[0] if "resolve the contradiction" in m.content
    )
    assert "Reviewer feedback" in revised_prompt  # feedback reached the revised analysis


async def test_loop_is_bounded_by_max_iterations() -> None:
    llm, _, graph = setup(max_iterations=2)
    llm.enqueue(analysis("v1"))
    llm.enqueue(needs_revision("a"))
    llm.enqueue(analysis("v2"))
    llm.enqueue(needs_revision("a~r1"))
    llm.enqueue(analysis("v3"))
    llm.enqueue(needs_revision("a~r2"))  # still unhappy, but the budget of rounds is spent

    out = await graph.ainvoke({"request": "q"})  # type: ignore[attr-defined]
    report = out["report"]

    assert report.iterations == 2
    assert report.approved is False
    assert report.open_issues  # unresolved findings are reported, not hidden
    assert "a~r3" not in out["results"]


async def test_unmappable_finding_does_not_loop() -> None:
    llm, _, graph = setup()
    llm.enqueue(analysis("x"))
    llm.enqueue(needs_revision(None))

    out = await graph.ainvoke({"request": "q"})  # type: ignore[attr-defined]

    assert out["report"].iterations == 0
    assert out["report"].approved is False
    assert len(out["report"].open_issues) == 1


async def test_approved_first_time_needs_no_revision() -> None:
    llm, _, graph = setup()
    llm.enqueue(analysis("ok"))
    llm.enqueue(ReviewResult(verdict=Verdict.APPROVED))

    out = await graph.ainvoke({"request": "q"})  # type: ignore[attr-defined]

    assert out["report"].iterations == 0
    assert out["report"].approved is True
