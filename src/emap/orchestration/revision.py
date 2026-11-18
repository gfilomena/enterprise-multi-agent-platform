"""Pure revision logic: turn the Reviewer's findings into new tasks.

Strategy: re-run the flagged tasks plus everything downstream of them, as new tasks that
supersede the old ones (`revises`). Upstream work that was not flagged (e.g. research)
is reused, not repeated. Deterministic and framework-free, so it is unit-testable.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping

from emap.domain import (
    AgentName,
    AgentResult,
    Finding,
    Plan,
    ReviewResult,
    Severity,
    TaskSpec,
    TaskStatus,
    Verdict,
)


def current_tasks(plan: Plan) -> tuple[TaskSpec, ...]:
    """Tasks not superseded by a revision."""
    superseded = {t.revises for t in plan.tasks if t.revises}
    return tuple(t for t in plan.tasks if t.id not in superseded)


def _succeeded(results: Mapping[str, AgentResult], task_id: str) -> bool:
    r = results.get(task_id)
    return r is not None and r.status is TaskStatus.SUCCEEDED


def actionable_findings(plan: Plan, results: Mapping[str, AgentResult]) -> tuple[Finding, ...]:
    """Findings from current reviews that point at a current, completed, non-reviewer task."""
    current = {t.id: t for t in current_tasks(plan)}
    out: list[Finding] = []
    for task in current.values():
        result = results.get(task.id)
        if task.agent is not AgentName.REVIEWER or result is None:
            continue
        review = result.payload
        if not isinstance(review, ReviewResult) or review.verdict is not Verdict.NEEDS_REVISION:
            continue
        for finding in review.findings:
            target = current.get(finding.task_id) if finding.task_id else None
            if (
                finding.severity is not Severity.INFO
                and target is not None
                and target.agent is not AgentName.REVIEWER
                and _succeeded(results, target.id)
            ):
                out.append(finding)
    return tuple(out)


def revise(plan: Plan, results: Mapping[str, AgentResult], iteration: int) -> Plan | None:
    """Extend the plan with revision tasks, or None when there is nothing actionable."""
    findings = actionable_findings(plan, results)
    if not findings:
        return None

    feedback: dict[str, list[str]] = defaultdict(list)
    for finding in findings:
        if finding.task_id:
            feedback[finding.task_id].append(finding.suggestion or finding.description)

    current = current_tasks(plan)
    rerun = set(feedback)
    changed = True
    while changed:  # downstream closure: whatever depends on a re-run task must re-run too
        changed = False
        for task in current:
            if task.id not in rerun and rerun & set(task.depends_on):
                rerun.add(task.id)
                changed = True

    round_no = iteration + 1
    new_id = {tid: f"{tid.split('~r')[0]}~r{round_no}" for tid in rerun}
    revised = tuple(
        TaskSpec(
            id=new_id[t.id],
            agent=t.agent,
            goal=t.goal,
            depends_on=tuple(new_id.get(d, d) for d in t.depends_on),
            acceptance_criteria=t.acceptance_criteria,
            feedback=t.feedback + tuple(feedback.get(t.id, ())),
            revises=t.id,
        )
        for t in current
        if t.id in rerun
    )
    return Plan(tasks=plan.tasks + revised)
