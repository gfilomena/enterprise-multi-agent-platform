"""Zero-cost stand-in for the LLM: valid, deterministic answers for every schema.

Used for demos and for developing the UI/API without spending money. It exercises the whole
graph (planning, parallel research, analysis, review, summary) but its content is canned.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeVar, cast

from pydantic import BaseModel

from emap.domain import (
    AgentName,
    AnalysisResult,
    Claim,
    Evidence,
    Plan,
    ResearchResult,
    ReviewResult,
    TaskSpec,
    Verdict,
)
from emap.llm.base import Message
from emap.llm.usage import record

T = TypeVar("T", bound=BaseModel)

# Fake token counts per call, so metering and the token budget can be exercised for free.
_FAKE_INPUT_TOKENS = 1500
_FAKE_OUTPUT_TOKENS = 300


class DemoChatModel:
    """Implements `ChatModel`. Answers are built from the schema, never from a network call."""

    def __init__(self) -> None:
        self._evidence_counter = 0

    async def generate_structured(self, messages: Sequence[Message], schema: type[T]) -> T:
        record(_FAKE_INPUT_TOKENS, _FAKE_OUTPUT_TOKENS)
        user_text = next((m.content for m in reversed(messages) if m.role == "user"), "")
        built = self._build(schema, user_text)
        if built is None:
            raise ValueError(f"demo model has no answer for schema {schema.__name__}")
        return cast(T, built)

    def _build(self, schema: type[BaseModel], user_text: str) -> Any:
        if schema is Plan:
            topic = user_text.strip().splitlines()[0][:120] if user_text.strip() else "the topic"
            return Plan(
                tasks=(
                    TaskSpec(id="t1", agent=AgentName.RESEARCH, goal=f"Benefits of: {topic}"),
                    TaskSpec(id="t2", agent=AgentName.RESEARCH, goal=f"Risks of: {topic}"),
                    TaskSpec(
                        id="t3",
                        agent=AgentName.ANALYSIS,
                        goal="Compare benefits and risks",
                        depends_on=("t1", "t2"),
                    ),
                    TaskSpec(
                        id="t4",
                        agent=AgentName.REVIEWER,
                        goal="Review the analysis",
                        depends_on=("t3",),
                    ),
                )
            )
        if schema is ResearchResult:
            self._evidence_counter += 1
            n = self._evidence_counter
            return ResearchResult(
                evidence=(
                    Evidence(
                        id=f"e{n}",
                        summary=f"[demo] Finding {n} gathered from canned sources.",
                        source_url=f"https://example.com/demo/{n}",
                    ),
                )
            )
        if schema is AnalysisResult:
            ids = sorted({f"e{n}" for n in range(1, self._evidence_counter + 1)}) or ["e1"]
            return AnalysisResult(
                claims=tuple(
                    Claim(statement=f"[demo] Claim supported by evidence {i}.", evidence_ids=(i,))
                    for i in ids
                ),
                patterns=("[demo] benefits and risks are in tension",),
            )
        if schema is ReviewResult:
            return ReviewResult(verdict=Verdict.APPROVED)
        if schema.__name__ == "FinalSummary":
            return schema(summary="[DEMO] Canned summary: no real model was called.")
        return None
