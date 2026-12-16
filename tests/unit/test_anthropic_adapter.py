from types import SimpleNamespace
from typing import Any, cast

import anthropic
import httpx2
import pytest
from anthropic import AsyncAnthropic
from pydantic import BaseModel

from emap.llm import Message, RetryingChatModel, RetryPolicy, TransientLLMError, measure
from emap.llm.anthropic_model import AnthropicChatModel, LLMOutputTruncatedError, LLMRefusalError


class Out(BaseModel):
    value: int


_DEFAULT = object()


def reply(
    parsed: Any = _DEFAULT, stop: str = "end_turn", category: str | None = None
) -> SimpleNamespace:
    parsed = Out(value=1) if parsed is _DEFAULT else parsed
    return SimpleNamespace(
        parsed_output=parsed,
        stop_reason=stop,
        stop_details=SimpleNamespace(category=category) if category else None,
        usage=SimpleNamespace(input_tokens=10, output_tokens=5),
    )


class FakeParse:
    """Stands in for client.beta.messages: scripted outcomes, recorded calls."""

    def __init__(self, *outcomes: Any) -> None:
        self.outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome


def model(fake: FakeParse, **kwargs: Any) -> AnthropicChatModel:
    client = cast(AsyncAnthropic, SimpleNamespace(beta=SimpleNamespace(messages=fake)))
    return AnthropicChatModel(client, "claude-opus-5-5", **kwargs)


def status_error(cls: type[anthropic.APIStatusError], code: int) -> anthropic.APIStatusError:
    response = httpx2.Response(code, request=httpx2.Request("POST", "https://api.test/v1"))
    return cls("boom", response=response, body=None)


MESSAGES = [
    Message(role="system", content="be brief"),
    Message(role="system", content="be exact"),
    Message(role="user", content="hello"),
]


async def test_request_shape_system_split_schema_and_fallbacks() -> None:
    fake = FakeParse(reply())
    out = await model(fake, max_tokens=1234).generate_structured(MESSAGES, Out)

    call = fake.calls[0]
    assert out.value == 1
    assert call["system"] == "be brief\n\nbe exact"
    assert call["messages"] == [{"role": "user", "content": "hello"}]  # system not duplicated
    assert call["output_format"] is Out
    assert call["model"] == "claude-opus-5-5" and call["max_tokens"] == 1234
    assert call["betas"] == ["server-side-fallback-2026-07-01"] and call["fallbacks"] == "default"


async def test_fallbacks_can_be_disabled_and_empty_system_is_omitted() -> None:
    fake = FakeParse(reply())
    await model(fake, fallbacks=False).generate_structured([MESSAGES[2]], Out)
    assert "fallbacks" not in fake.calls[0] and "betas" not in fake.calls[0]
    assert "system" not in fake.calls[0]


async def test_token_usage_is_recorded_into_the_active_meter() -> None:
    with measure() as meter:
        await model(FakeParse(reply())).generate_structured(MESSAGES, Out)
    assert (meter.input_tokens, meter.output_tokens) == (10, 5)


@pytest.mark.parametrize(
    "error",
    [
        status_error(anthropic.RateLimitError, 429),
        status_error(anthropic.InternalServerError, 503),
        status_error(anthropic.InternalServerError, 529),
        anthropic.APIConnectionError(request=httpx2.Request("POST", "https://api.test")),
    ],
)
async def test_transient_failures_map_to_transient_error(error: Exception) -> None:
    with pytest.raises(TransientLLMError):
        await model(FakeParse(error)).generate_structured(MESSAGES, Out)


async def test_client_errors_are_not_transient() -> None:
    with pytest.raises(anthropic.BadRequestError):
        await model(FakeParse(status_error(anthropic.BadRequestError, 400))).generate_structured(
            MESSAGES, Out
        )


async def test_refusal_is_permanent_and_never_retried() -> None:
    fake = FakeParse(reply(parsed=None, stop="refusal", category="cyber"))

    async def no_sleep(_: float) -> None:
        return None

    retrying = RetryingChatModel(model(fake), RetryPolicy(max_attempts=3), no_sleep)
    with pytest.raises(LLMRefusalError, match="cyber"):
        await retrying.generate_structured(MESSAGES, Out)
    assert len(fake.calls) == 1


async def test_truncated_and_empty_outputs_raise() -> None:
    with pytest.raises(LLMOutputTruncatedError):
        await model(FakeParse(reply(parsed=None, stop="max_tokens"))).generate_structured(
            MESSAGES, Out
        )
    with pytest.raises(ValueError, match="no structured output"):
        await model(FakeParse(reply(parsed=None))).generate_structured(MESSAGES, Out)


async def test_rate_limit_then_success_through_the_retry_decorator() -> None:
    fake = FakeParse(status_error(anthropic.RateLimitError, 429), reply())
    delays: list[float] = []

    async def sleep(d: float) -> None:
        delays.append(d)

    retrying = RetryingChatModel(model(fake), RetryPolicy(max_attempts=3, jitter=0), sleep)
    assert (await retrying.generate_structured(MESSAGES, Out)).value == 1
    assert len(fake.calls) == 2 and delays == [0.5]
