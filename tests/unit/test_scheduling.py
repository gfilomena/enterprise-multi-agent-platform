from emap.domain import AgentName, AgentResult, Plan, ResearchResult, TaskSpec, TaskStatus, Usage
from emap.orchestration.scheduling import ready_tasks, settle, tokens_used


def task(id_: str, *deps: str) -> TaskSpec:
    return TaskSpec(id=id_, agent=AgentName.RESEARCH, goal=id_, depends_on=deps)


def ok(id_: str, tokens: int = 0) -> AgentResult:
    return AgentResult(
        task_id=id_,
        agent=AgentName.RESEARCH,
        status=TaskStatus.SUCCEEDED,
        payload=ResearchResult(),
        usage=Usage(input_tokens=tokens),
    )


def bad(id_: str) -> AgentResult:
    return AgentResult(
        task_id=id_, agent=AgentName.RESEARCH, status=TaskStatus.FAILED, error="boom"
    )


PLAN = Plan(tasks=(task("a"), task("b", "a"), task("c", "b")))


def test_ready_excludes_tasks_that_already_have_a_result() -> None:
    assert [t.id for t in ready_tasks(PLAN, {})] == ["a"]
    assert [t.id for t in ready_tasks(PLAN, {"a": ok("a")})] == ["b"]


def test_failed_dependency_is_never_ready() -> None:
    assert ready_tasks(PLAN, {"a": bad("a")}) == ()


def test_settle_cascades_failures_to_fixpoint() -> None:
    added = settle(PLAN, {"a": bad("a")}, token_budget=1000)
    assert set(added) == {"b", "c"}
    assert "dependency failed: a" in (added["b"].error or "")
    assert "dependency failed: b" in (added["c"].error or "")


def test_settle_marks_everything_pending_when_budget_exceeded() -> None:
    results = {"a": ok("a", tokens=500)}
    assert tokens_used(results) == 500
    added = settle(PLAN, results, token_budget=100)
    assert set(added) == {"b", "c"}
    assert all("budget" in (r.error or "") for r in added.values())


def test_settle_is_noop_when_all_is_well() -> None:
    assert settle(PLAN, {"a": ok("a")}, token_budget=1000) == {}
