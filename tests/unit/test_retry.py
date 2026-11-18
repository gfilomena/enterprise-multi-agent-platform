import pytest
from pydantic import BaseModel

from emap.llm import FakeChatModel, Message, RetryingChatModel, RetryPolicy, TransientLLMError
from emap.llm.retry import generate_checked
from tests.fakes import FlakyChatModel


class Out(BaseModel):
    value: int


def make(failures: int, attempts: int = 3, error: Exception | None = None):  # type: ignore[no-untyped-def]
    fake = FakeChatModel()
    fake.enqueue(Out(value=1))
    flaky = FlakyChatModel(fake, failures, error)
    delays: list[float] = []

    async def sleep(d: float) -> None:
        delays.append(d)

    model = RetryingChatModel(
        flaky,
        RetryPolicy(max_attempts=attempts, base_delay_s=1.0, max_delay_s=3.0),
        sleep,
        lambda: 0.5,
    )
    return model, flaky, delays


async def test_transient_errors_are_retried_with_exponential_backoff() -> None:
    model, flaky, delays = make(failures=2)
    assert (await model.generate_structured([], Out)).value == 1
    assert flaky.attempts == 3
    assert delays == [1.0, 2.0]  # 1s, 2s (rng=0.5 -> zero jitter)


async def test_backoff_is_capped() -> None:
    assert RetryPolicy(base_delay_s=1.0, max_delay_s=3.0, jitter=0).delay(10) == 3.0


async def test_gives_up_after_max_attempts_and_raises_last_error() -> None:
    model, flaky, _ = make(failures=10, attempts=3)
    with pytest.raises(TransientLLMError):
        await model.generate_structured([], Out)
    assert flaky.attempts == 3


async def test_permanent_errors_are_not_retried() -> None:
    model, flaky, delays = make(failures=5, error=PermissionError("bad key"))
    with pytest.raises(PermissionError):
        await model.generate_structured([], Out)
    assert flaky.attempts == 1 and delays == []


async def test_invalid_output_is_retried_with_feedback_without_echoing_input() -> None:
    class Stub:
        def __init__(self) -> None:
            self.seen: list[list[Message]] = []

        async def generate_structured(self, messages, schema):  # type: ignore[no-untyped-def]
            self.seen.append(list(messages))
            if len(self.seen) == 1:
                return Out.model_validate({"value": "SECRET-HOSTILE-TEXT"})
            return Out(value=2)

    async def no_sleep(_: float) -> None:
        return None

    stub = Stub()
    model = RetryingChatModel(stub, RetryPolicy(max_attempts=2), no_sleep)
    out = await model.generate_structured([Message(role="user", content="q")], Out)
    assert out.value == 2
    feedback = stub.seen[1][-1].content
    assert "value" in feedback and "SECRET-HOSTILE-TEXT" not in feedback


async def test_generate_checked_retries_once_with_reason_then_raises() -> None:
    fake = FakeChatModel()
    fake.enqueue(Out(value=0))
    fake.enqueue(Out(value=0))
    with pytest.raises(ValueError, match="positive"):
        await generate_checked(
            fake, [], Out, lambda o: "must be positive" if o.value <= 0 else None, attempts=2
        )
    assert "must be positive" in fake.calls[1][0][-1].content
