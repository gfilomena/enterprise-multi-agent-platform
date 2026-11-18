"""Explicit graph state. `results` has a reducer so parallel writers merge safely."""

from __future__ import annotations

from typing import Annotated, TypedDict

from emap.domain import AgentResult, Plan, Report, TaskSpec


def merge_results(
    left: dict[str, AgentResult], right: dict[str, AgentResult]
) -> dict[str, AgentResult]:
    """Reducer: combine result maps by task_id (right wins on a re-run)."""
    return {**left, **right}


class SupervisorState(TypedDict, total=False):
    request: str
    plan: Plan
    results: Annotated[dict[str, AgentResult], merge_results]
    iteration: int
    report: Report


class WorkerInput(TypedDict):
    """Private input of one worker invocation (sent via Send): its task and the results
    of its upstream tasks, never the full state."""

    task: TaskSpec
    upstream: tuple[AgentResult, ...]
