from __future__ import annotations

import time
from collections.abc import Sequence

from emap.agents.context import UNTRUSTED_NOTE, evidence_ids, render_task, render_upstream
from emap.agents.results import fail, succeed
from emap.domain import AgentResult, AnalysisResult, TaskSpec
from emap.llm import ChatModel, Message, generate_checked

SYSTEM = (
    "You are an Analysis Agent. Using ONLY the evidence provided, identify patterns and "
    "state claims. Every claim must cite the ids of the evidence supporting it. "
    "Do not use outside knowledge. " + UNTRUSTED_NOTE
)


class AnalysisAgent:
    """Analyses upstream evidence. Has NO external tools by design (least privilege)."""

    def __init__(self, llm: ChatModel) -> None:
        self._llm = llm

    async def run(self, task: TaskSpec, upstream: Sequence[AgentResult] = ()) -> AgentResult:
        started = time.perf_counter()
        try:
            known = evidence_ids(upstream)
            if not known:
                raise ValueError("no evidence available to analyze")

            def check(result: AnalysisResult) -> str | None:
                cited = {e for claim in result.claims for e in claim.evidence_ids}
                if cited - known:
                    return (
                        f"claims cite unknown evidence {sorted(cited - known)}; "
                        f"valid evidence ids are {sorted(known)}"
                    )
                return None

            payload = await generate_checked(
                self._llm,
                [
                    Message(role="system", content=SYSTEM),
                    Message(
                        role="user", content=render_task(task) + "\n" + render_upstream(upstream)
                    ),
                ],
                AnalysisResult,
                check,
            )
        except Exception as exc:  # boundary: failures become FAILED results
            return fail(task, exc, started)
        return succeed(task, payload, started)
