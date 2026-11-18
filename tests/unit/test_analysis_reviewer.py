import pytest
from pydantic import ValidationError

from emap.agents.analysis import AnalysisAgent
from emap.agents.reviewer import ReviewerAgent
from emap.domain import (
    AgentName,
    AgentResult,
    AnalysisResult,
    Claim,
    Evidence,
    Finding,
    ResearchResult,
    ReviewResult,
    Severity,
    TaskSpec,
    TaskStatus,
    Verdict,
)
from emap.llm import FakeChatModel

EVIDENCE = AgentResult(
    task_id="r",
    agent=AgentName.RESEARCH,
    status=TaskStatus.SUCCEEDED,
    payload=ResearchResult(evidence=(Evidence(id="e1", summary="sky is blue"),)),
)
ANALYSIS_TASK = TaskSpec(id="a", agent=AgentName.ANALYSIS, goal="analyze", feedback=("be precise",))
REVIEW_TASK = TaskSpec(id="v", agent=AgentName.REVIEWER, goal="review")


async def test_analysis_fails_without_evidence() -> None:
    result = await AnalysisAgent(FakeChatModel()).run(ANALYSIS_TASK, ())
    assert result.status is TaskStatus.FAILED
    assert "no evidence" in (result.error or "")


def bad_claim() -> AnalysisResult:
    return AnalysisResult(claims=(Claim(statement="x", evidence_ids=("e999",)),))


async def test_analysis_fails_after_repeated_hallucinated_citations() -> None:
    llm = FakeChatModel()
    llm.enqueue(bad_claim())
    llm.enqueue(bad_claim())
    result = await AnalysisAgent(llm).run(ANALYSIS_TASK, (EVIDENCE,))
    assert result.status is TaskStatus.FAILED
    assert "e999" in (result.error or "")


async def test_analysis_recovers_when_retry_with_feedback_fixes_citations() -> None:
    llm = FakeChatModel()
    llm.enqueue(bad_claim())
    llm.enqueue(AnalysisResult(claims=(Claim(statement="x", evidence_ids=("e1",)),)))
    result = await AnalysisAgent(llm).run(ANALYSIS_TASK, (EVIDENCE,))
    assert result.status is TaskStatus.SUCCEEDED
    retry_prompt = llm.calls[1][0][-1].content
    assert "e999" in retry_prompt and "e1" in retry_prompt  # told what was wrong and what is valid


async def test_analysis_prompt_has_feedback_and_fenced_upstream() -> None:
    llm = FakeChatModel()
    llm.enqueue(AnalysisResult(claims=(Claim(statement="x", evidence_ids=("e1",)),)))
    result = await AnalysisAgent(llm).run(ANALYSIS_TASK, (EVIDENCE,))
    assert result.status is TaskStatus.SUCCEEDED
    system, user = llm.calls[0][0]
    assert "UNTRUSTED" in system.content
    assert "be precise" in user.content
    assert "<upstream_data>" in user.content and "e1" in user.content


async def test_reviewer_makes_unknown_task_ids_non_actionable() -> None:
    llm = FakeChatModel()
    llm.enqueue(
        ReviewResult(
            verdict=Verdict.NEEDS_REVISION,
            findings=(
                Finding(severity=Severity.BLOCKER, description="d", task_id="r"),
                Finding(severity=Severity.BLOCKER, description="d", task_id="ghost"),
            ),
        )
    )
    result = await ReviewerAgent(llm).run(REVIEW_TASK, (EVIDENCE,))
    assert isinstance(result.payload, ReviewResult)
    assert [f.task_id for f in result.payload.findings] == ["r", None]


async def test_reviewer_fails_with_nothing_to_review() -> None:
    result = await ReviewerAgent(FakeChatModel()).run(REVIEW_TASK, ())
    assert result.status is TaskStatus.FAILED


def test_approved_review_cannot_carry_blockers() -> None:
    with pytest.raises(ValidationError, match="blocker"):
        ReviewResult(
            verdict=Verdict.APPROVED,
            findings=(Finding(severity=Severity.BLOCKER, description="d"),),
        )
