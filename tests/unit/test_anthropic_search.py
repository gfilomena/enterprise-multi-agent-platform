from types import SimpleNamespace
from typing import Any, cast

import pytest
from anthropic import AsyncAnthropic

from emap.llm import measure
from emap.tools.anthropic_search import AnthropicWebSearch


def search_result(url: str, title: str) -> SimpleNamespace:
    return SimpleNamespace(url=url, title=title)


def tool_result(*results: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(type="web_search_tool_result", content=list(results))


def text(body: str, *cited: tuple[str, str, str]) -> SimpleNamespace:
    citations = [
        SimpleNamespace(type="web_search_result_location", url=u, title=t, cited_text=c)
        for u, t, c in cited
    ]
    return SimpleNamespace(type="text", text=body, citations=citations)


def response(content: list[Any], stop: str = "end_turn") -> SimpleNamespace:
    return SimpleNamespace(
        content=content,
        stop_reason=stop,
        usage=SimpleNamespace(input_tokens=100, output_tokens=20),
    )


class FakeMessages:
    def __init__(self, *responses: SimpleNamespace) -> None:
        self.responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> SimpleNamespace:
        self.calls.append(kwargs)
        return self.responses.pop(0)


def tool(fake: FakeMessages) -> AnthropicWebSearch:
    client = cast(AsyncAnthropic, SimpleNamespace(messages=fake))
    return AnthropicWebSearch(client, "claude-opus-5-5", max_uses=3)


async def test_hits_combine_titles_with_cited_text_and_fall_back_to_title() -> None:
    fake = FakeMessages(
        response(
            [
                tool_result(
                    search_result("https://a.test", "A"), search_result("https://b.test", "B")
                ),
                text("answer", ("https://a.test", "A", "water boils at 100C")),
            ]
        )
    )
    hits = await tool(fake).search("boiling point")

    by_url = {h.url: h for h in hits}
    assert by_url["https://a.test"].snippet == "water boils at 100C"
    assert by_url["https://b.test"].snippet == "B"  # no citation -> title as snippet
    call = fake.calls[0]
    assert call["tools"] == [{"type": "web_search_20260318", "name": "web_search", "max_uses": 3}]
    assert "boiling point" in call["messages"][0]["content"]


async def test_paused_turns_are_resumed_and_usage_is_metered() -> None:
    paused = response([tool_result(search_result("https://a.test", "A"))], stop="pause_turn")
    done = response([text("ok", ("https://a.test", "A", "fact"))])
    fake = FakeMessages(paused, done)

    with measure() as meter:
        hits = await tool(fake).search("q")

    assert len(fake.calls) == 2
    assert fake.calls[1]["messages"][-1]["role"] == "assistant"  # paused content sent back
    assert [h.url for h in hits] == ["https://a.test"]
    assert meter.total == 240


async def test_error_object_in_a_200_response_raises() -> None:
    error = SimpleNamespace(
        type="web_search_tool_result", content=SimpleNamespace(error_code="unavailable")
    )
    with pytest.raises(RuntimeError, match="unavailable"):
        await tool(FakeMessages(response([error]))).search("q")


async def test_an_error_among_good_results_is_ignored() -> None:
    failure = SimpleNamespace(error_code="max_uses_exceeded")
    error = SimpleNamespace(type="web_search_tool_result", content=failure)
    good = tool_result(search_result("https://a.test", "A"))
    hits = await tool(FakeMessages(response([good, error]))).search("q")
    assert [h.url for h in hits] == ["https://a.test"]
