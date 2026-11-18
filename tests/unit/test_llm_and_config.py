import pytest
from pydantic import ValidationError

from emap.config import Settings
from emap.domain import AgentName, Plan, ResearchResult, TaskSpec
from emap.llm import FakeChatModel, Message


async def test_fake_returns_scripted_response_and_records_call() -> None:
    llm = FakeChatModel()
    plan = Plan(tasks=(TaskSpec(id="a", agent=AgentName.RESEARCH, goal="g"),))
    llm.enqueue(plan)

    out = await llm.generate_structured([Message(role="user", content="hi")], Plan)

    assert out == plan
    assert llm.calls[0][1] is Plan


async def test_fake_fails_loudly_when_unscripted() -> None:
    llm = FakeChatModel()
    with pytest.raises(AssertionError, match="ResearchResult"):
        await llm.generate_structured([], ResearchResult)


def test_settings_defaults_and_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMAP_MAX_ITERATIONS", "5")
    assert Settings(_env_file=None).max_iterations == 5


def test_settings_validate_bounds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EMAP_MAX_CONCURRENCY", "0")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)
