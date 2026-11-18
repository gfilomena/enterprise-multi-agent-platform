from __future__ import annotations

import time
from collections.abc import Sequence

from emap.agents.context import UNTRUSTED_NOTE, render_task, render_upstream
from emap.agents.results import fail, succeed
from emap.domain import AgentResult, ReviewResult, TaskSpec
from emap.llm import ChatModel, Message

SYSTEM = (
    "You are a Reviewer Agent. Check that every claim is supported by the cited evidence, "
    "and detect contradictions, unsupported leaps and gaps. Return verdict 'approved' only "
    "if there are no blocking problems. For each problem raise a finding; set its task_id to "
    "the id of the task that must be redone and give a concrete suggestion. " + UNTRUSTED_NOTE
)


class ReviewerAgent:
    """Validates upstream work. Produces actionable findings, never edits anything itself."""

    def __init__(self, llm: ChatModel) -> None:
        self._llm = llm

    async def run(self, task: TaskSpec, upstream: Sequence[AgentResult] = ()) -> AgentResult:
        started = time.perf_counter()
        try:
            if not upstream:
                raise ValueError("nothing to review")
            review = await self._llm.generate_structured(
                [
                    Message(role="system", content=SYSTEM),
                    Message(
                        role="user", content=render_task(task) + "\n" + render_upstream(upstream)
                    ),
                ],
                ReviewResult,
            )
            known = {r.task_id for r in upstream}
            # A finding pointing at a task that does not exist is kept but not actionable.
            payload = review.model_copy(
                update={
                    "findings": tuple(
                        f if f.task_id in known else f.model_copy(update={"task_id": None})
                        for f in review.findings
                    )
                }
            )
        except Exception as exc:  # boundary: failures become FAILED results
            return fail(task, exc, started)
        return succeed(task, payload, started)
