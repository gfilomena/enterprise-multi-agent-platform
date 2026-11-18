"""Pure scheduling rules (no LangGraph, no LLM): what can run, what can never run.

Keeping this deterministic and framework-free makes it unit-testable and keeps the
decision "what is dispatched" out of the LLM's hands.
"""

from __future__ import annotations

from collections.abc import Mapping

from emap.domain import AgentResult, Plan, TaskSpec, TaskStatus


def failed_result(task: TaskSpec, error: str) -> AgentResult:
    return AgentResult(task_id=task.id, agent=task.agent, status=TaskStatus.FAILED, error=error)


def ready_tasks(plan: Plan, results: Mapping[str, AgentResult]) -> tuple[TaskSpec, ...]:
    """Tasks with no result yet whose dependencies have all SUCCEEDED."""
    succeeded = frozenset(i for i, r in results.items() if r.status is TaskStatus.SUCCEEDED)
    return tuple(t for t in plan.ready_tasks(succeeded) if t.id not in results)


def tokens_used(results: Mapping[str, AgentResult]) -> int:
    return sum(r.usage.input_tokens + r.usage.output_tokens for r in results.values())


def settle(
    plan: Plan, results: Mapping[str, AgentResult], token_budget: int
) -> dict[str, AgentResult]:
    """Failed results for tasks that can never run: budget exhausted, or a dependency failed.

    Cascading failures are resolved to a fixpoint so the run always terminates with
    every task accounted for (succeeded or failed), never silently missing.
    """
    merged = dict(results)
    pending = [t for t in plan.tasks if t.id not in merged]
    added: dict[str, AgentResult] = {}

    if tokens_used(merged) > token_budget:
        for task in pending:
            added[task.id] = failed_result(task, "token budget exhausted")
        return added

    changed = True
    while changed:
        changed = False
        for task in pending:
            if task.id in merged:
                continue
            bad = [
                d for d in task.depends_on if d in merged and merged[d].status is TaskStatus.FAILED
            ]
            if bad:
                result = failed_result(task, f"dependency failed: {', '.join(bad)}")
                merged[task.id] = added[task.id] = result
                changed = True
    return added


def upstream_results(
    plan: Plan, task: TaskSpec, results: Mapping[str, AgentResult]
) -> tuple[AgentResult, ...]:
    """Successful results of every task `task` transitively depends on (plan order)."""
    by_id = {t.id: t for t in plan.tasks}
    seen: set[str] = set()
    stack = list(task.depends_on)
    while stack:
        tid = stack.pop()
        if tid not in seen:
            seen.add(tid)
            stack.extend(by_id[tid].depends_on)
    return tuple(
        results[t.id]
        for t in plan.tasks
        if t.id in seen and t.id in results and results[t.id].status is TaskStatus.SUCCEEDED
    )
