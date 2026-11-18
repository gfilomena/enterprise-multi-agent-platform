import pytest
from pydantic import ValidationError

from emap.domain import (
    AgentName,
    AgentResult,
    Plan,
    ResearchResult,
    TaskSpec,
    TaskStatus,
)


def task(id_: str, *deps: str, agent: AgentName = AgentName.RESEARCH) -> TaskSpec:
    return TaskSpec(id=id_, agent=agent, goal=f"goal {id_}", depends_on=deps)


class TestPlan:
    def test_ready_tasks_respects_dependencies(self) -> None:
        plan = Plan(tasks=(task("a"), task("b"), task("c", "a", "b")))
        assert {t.id for t in plan.ready_tasks(frozenset())} == {"a", "b"}
        assert {t.id for t in plan.ready_tasks(frozenset({"a"}))} == {"b"}
        assert {t.id for t in plan.ready_tasks(frozenset({"a", "b"}))} == {"c"}

    def test_rejects_duplicate_ids(self) -> None:
        with pytest.raises(ValidationError, match="unique"):
            Plan(tasks=(task("a"), task("a")))

    def test_rejects_unknown_dependency(self) -> None:
        with pytest.raises(ValidationError, match="unknown"):
            Plan(tasks=(task("a", "zzz"),))

    def test_rejects_self_dependency(self) -> None:
        with pytest.raises(ValidationError, match="itself"):
            Plan(tasks=(task("a", "a"),))

    def test_rejects_cycle(self) -> None:
        with pytest.raises(ValidationError, match="cycle"):
            Plan(tasks=(task("a", "b"), task("b", "a")))

    def test_rejects_empty_plan(self) -> None:
        with pytest.raises(ValidationError):
            Plan(tasks=())


class TestAgentResult:
    def test_succeeded_requires_payload(self) -> None:
        with pytest.raises(ValidationError, match="payload"):
            AgentResult(task_id="a", agent=AgentName.RESEARCH, status=TaskStatus.SUCCEEDED)

    def test_failed_requires_error(self) -> None:
        with pytest.raises(ValidationError, match="error"):
            AgentResult(task_id="a", agent=AgentName.RESEARCH, status=TaskStatus.FAILED)

    def test_valid_success(self) -> None:
        result = AgentResult(
            task_id="a",
            agent=AgentName.RESEARCH,
            status=TaskStatus.SUCCEEDED,
            payload=ResearchResult(),
        )
        assert result.payload is not None

    def test_models_are_immutable(self) -> None:
        t = task("a")
        with pytest.raises(ValidationError):
            t.goal = "changed"  # type: ignore[misc]

    def test_unknown_fields_rejected(self) -> None:
        with pytest.raises(ValidationError):
            TaskSpec(id="a", agent=AgentName.RESEARCH, goal="g", bogus=1)  # type: ignore[call-arg]
