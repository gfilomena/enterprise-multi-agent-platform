from emap.domain import (
    AgentName,
    AgentResult,
    Finding,
    Plan,
    ResearchResult,
    ReviewResult,
    Severity,
    TaskSpec,
    TaskStatus,
    Verdict,
)
from emap.orchestration.revision import current_tasks, revise


def task(id_: str, agent: AgentName, *deps: str) -> TaskSpec:
    return TaskSpec(id=id_, agent=agent, goal=id_, depends_on=deps)


def done(id_: str, agent: AgentName, payload: object) -> AgentResult:
    return AgentResult(
        task_id=id_,
        agent=agent,
        status=TaskStatus.SUCCEEDED,
        payload=payload,
    )


PLAN = Plan(
    tasks=(
        task("r", AgentName.RESEARCH),
        task("a", AgentName.ANALYSIS, "r"),
        task("v", AgentName.REVIEWER, "a"),
    )
)


def results_with(
    *findings: Finding, verdict: Verdict = Verdict.NEEDS_REVISION
) -> dict[str, AgentResult]:
    return {
        "r": done("r", AgentName.RESEARCH, ResearchResult()),
        "a": done("a", AgentName.ANALYSIS, ResearchResult()),
        "v": done("v", AgentName.REVIEWER, ReviewResult(verdict=verdict, findings=findings)),
    }


def blocker(task_id: str | None, suggestion: str = "fix it") -> Finding:
    return Finding(
        severity=Severity.BLOCKER, description="bad", task_id=task_id, suggestion=suggestion
    )


def test_flagged_task_and_downstream_are_rerun_upstream_is_reused() -> None:
    revised = revise(PLAN, results_with(blocker("a")), iteration=0)
    assert revised is not None
    new = {t.id: t for t in revised.tasks if t.revises}
    assert set(new) == {"a~r1", "v~r1"}  # research "r" is NOT repeated
    assert new["a~r1"].depends_on == ("r",)  # unchanged upstream still points at old result
    assert new["v~r1"].depends_on == ("a~r1",)  # downstream remapped to the new analysis
    assert new["a~r1"].feedback == ("fix it",)
    assert new["v~r1"].feedback == ()


def test_current_tasks_hides_superseded() -> None:
    revised = revise(PLAN, results_with(blocker("a")), iteration=0)
    assert revised is not None
    assert {t.id for t in current_tasks(revised)} == {"r", "a~r1", "v~r1"}


def test_second_round_ids_stay_unique() -> None:
    first = revise(PLAN, results_with(blocker("a")), iteration=0)
    assert first is not None
    results = {
        "r": done("r", AgentName.RESEARCH, ResearchResult()),
        "a~r1": done("a~r1", AgentName.ANALYSIS, ResearchResult()),
        "v~r1": done(
            "v~r1",
            AgentName.REVIEWER,
            ReviewResult(verdict=Verdict.NEEDS_REVISION, findings=(blocker("a~r1"),)),
        ),
    }
    second = revise(first, results, iteration=1)
    assert second is not None
    assert {"a~r2", "v~r2"} <= {t.id for t in second.tasks}


def test_nothing_to_do_when_approved_info_only_or_unmappable() -> None:
    assert revise(PLAN, results_with(verdict=Verdict.APPROVED), 0) is None
    info = Finding(severity=Severity.INFO, description="nit", task_id="a")
    assert revise(PLAN, results_with(info), 0) is None
    assert revise(PLAN, results_with(blocker(None)), 0) is None
    assert revise(PLAN, results_with(blocker("ghost")), 0) is None
    assert revise(PLAN, results_with(blocker("v")), 0) is None  # reviewers are not re-run directly
