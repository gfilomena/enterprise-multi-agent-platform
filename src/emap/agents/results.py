from __future__ import annotations

import time

from emap.domain import AgentResult, Payload, TaskSpec, TaskStatus, Usage


def succeed(task: TaskSpec, payload: Payload, started: float) -> AgentResult:
    return AgentResult(
        task_id=task.id,
        agent=task.agent,
        status=TaskStatus.SUCCEEDED,
        payload=payload,
        usage=Usage(duration_s=time.perf_counter() - started),
    )


def fail(task: TaskSpec, exc: Exception, started: float) -> AgentResult:
    return AgentResult(
        task_id=task.id,
        agent=task.agent,
        status=TaskStatus.FAILED,
        error=f"{type(exc).__name__}: {exc}",
        usage=Usage(duration_s=time.perf_counter() - started),
    )
