"""Domain contracts shared by supervisor and agents.

Pure Pydantic: this module must never import LangGraph or any I/O library.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DomainModel(BaseModel):
    """Base class: immutable and strict about unknown fields."""

    model_config = ConfigDict(frozen=True, extra="forbid")


class AgentName(StrEnum):
    RESEARCH = "research"
    ANALYSIS = "analysis"
    REVIEWER = "reviewer"


class TaskStatus(StrEnum):
    SUCCEEDED = "succeeded"
    FAILED = "failed"


class Severity(StrEnum):
    INFO = "info"
    WARNING = "warning"
    BLOCKER = "blocker"


class Verdict(StrEnum):
    APPROVED = "approved"
    NEEDS_REVISION = "needs_revision"


# --- Supervisor -> agent -----------------------------------------------------


class TaskSpec(DomainModel):
    """Typed instruction sent from the Supervisor to a single worker."""

    id: str = Field(min_length=1)
    agent: AgentName
    goal: str = Field(min_length=1)
    depends_on: tuple[str, ...] = ()
    acceptance_criteria: tuple[str, ...] = ()
    feedback: tuple[str, ...] = ()  # reviewer guidance attached when a task is re-run
    revises: str | None = None  # id of the task this one supersedes (revision loop)


class Plan(DomainModel):
    """A DAG of tasks produced by the Supervisor's planner."""

    tasks: tuple[TaskSpec, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_dag(self) -> Plan:
        ids = [t.id for t in self.tasks]
        if len(set(ids)) != len(ids):
            raise ValueError("task ids must be unique")
        known = set(ids)
        for task in self.tasks:
            missing = set(task.depends_on) - known
            if missing:
                raise ValueError(f"task {task.id!r} depends on unknown tasks: {sorted(missing)}")
            if task.id in task.depends_on:
                raise ValueError(f"task {task.id!r} depends on itself")
            if task.revises is not None and task.revises not in known:
                raise ValueError(f"task {task.id!r} revises unknown task {task.revises!r}")
        self._assert_acyclic()
        return self

    def _assert_acyclic(self) -> None:
        deps = {t.id: set(t.depends_on) for t in self.tasks}
        resolved: set[str] = set()
        while deps:
            ready = {tid for tid, d in deps.items() if d <= resolved}
            if not ready:
                raise ValueError("plan contains a dependency cycle")
            resolved |= ready
            for tid in ready:
                del deps[tid]

    def ready_tasks(self, done: frozenset[str]) -> tuple[TaskSpec, ...]:
        """Tasks not yet done whose dependencies are all done."""
        return tuple(t for t in self.tasks if t.id not in done and set(t.depends_on) <= done)


# --- Agent payloads ----------------------------------------------------------


class Evidence(DomainModel):
    id: str = Field(min_length=1)
    summary: str
    source_url: str | None = None


class ResearchResult(DomainModel):
    kind: Literal["research"] = "research"
    evidence: tuple[Evidence, ...] = ()


class Claim(DomainModel):
    statement: str
    evidence_ids: tuple[str, ...] = Field(min_length=1)


class AnalysisResult(DomainModel):
    kind: Literal["analysis"] = "analysis"
    claims: tuple[Claim, ...] = ()
    patterns: tuple[str, ...] = ()


class Finding(DomainModel):
    """An actionable issue raised by the Reviewer."""

    severity: Severity
    description: str
    task_id: str | None = None
    suggestion: str | None = None


class ReviewResult(DomainModel):
    kind: Literal["review"] = "review"
    verdict: Verdict
    findings: tuple[Finding, ...] = ()

    @model_validator(mode="after")
    def _approved_has_no_blockers(self) -> ReviewResult:
        if self.verdict is Verdict.APPROVED and any(
            f.severity is Severity.BLOCKER for f in self.findings
        ):
            raise ValueError("an approved review cannot contain blocker findings")
        return self


Payload = Annotated[ResearchResult | AnalysisResult | ReviewResult, Field(discriminator="kind")]


# --- Agent -> supervisor -----------------------------------------------------


class Usage(DomainModel):
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    duration_s: float = Field(default=0.0, ge=0)


class AgentResult(DomainModel):
    task_id: str
    agent: AgentName
    status: TaskStatus
    payload: Payload | None = None
    error: str | None = None
    usage: Usage = Usage()

    @model_validator(mode="after")
    def _consistent(self) -> AgentResult:
        if self.status is TaskStatus.SUCCEEDED and self.payload is None:
            raise ValueError("a succeeded result requires a payload")
        if self.status is TaskStatus.FAILED and not self.error:
            raise ValueError("a failed result requires an error message")
        return self


class Report(DomainModel):
    request: str
    summary: str
    claims: tuple[Claim, ...] = ()
    open_issues: tuple[Finding, ...] = ()
    failed_tasks: tuple[str, ...] = ()
    iterations: int = 0  # number of revision rounds performed
    approved: bool | None = None  # None = no review took place
