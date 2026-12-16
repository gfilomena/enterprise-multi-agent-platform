from emap.__main__ import format_report
from emap.application import RunResult
from emap.domain import Claim, Finding, Report, Severity


def test_format_report_shows_summary_claims_review_and_problems() -> None:
    report = Report(
        request="q",
        summary="the summary",
        claims=(Claim(statement="water boils at 100C", evidence_ids=("e1",)),),
        open_issues=(Finding(severity=Severity.WARNING, description="weak source"),),
        failed_tasks=("t9",),
        iterations=2,
        approved=False,
    )
    text = format_report(RunResult(run_id="abc", report=report))
    for expected in (
        "run: abc",
        "the summary",
        "water boils at 100C  [e1]",
        "NOT approved",
        "2 revision(s)",
        "[warning] weak source",
        "Failed tasks: t9",
    ):
        assert expected in text


def test_format_report_without_review() -> None:
    text = format_report(RunResult(run_id="x", report=Report(request="q", summary="s")))
    assert "no review" in text
