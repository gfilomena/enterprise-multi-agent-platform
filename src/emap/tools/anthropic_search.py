"""SearchTool backed by Anthropic's server-side web search (no extra key or service).

Results expose only title and url; the readable text comes from the citations the model
attaches to its answer. Output is untrusted web content and is fenced downstream.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from typing import Any

from anthropic import AsyncAnthropic

from emap.llm.usage import record
from emap.tools.search import SearchHit

MAX_PAUSE_RESUMES = 3


class AnthropicWebSearch:
    def __init__(
        self,
        client: AsyncAnthropic,
        model: str,
        max_uses: int = 5,
        max_tokens: int = 4096,
    ) -> None:
        self._client = client
        self._model = model
        self._max_uses = max_uses
        self._max_tokens = max_tokens

    async def search(self, query: str) -> Sequence[SearchHit]:
        messages: list[dict[str, Any]] = [
            {
                "role": "user",
                "content": f"Search the web for: {query}\n"
                "Then summarize the relevant facts you found, citing your sources.",
            }
        ]
        tools: list[dict[str, Any]] = [
            {"type": "web_search_20260318", "name": "web_search", "max_uses": self._max_uses}
        ]
        content: list[Any] = []
        for _ in range(MAX_PAUSE_RESUMES + 1):
            request: dict[str, Any] = {
                "model": self._model,
                "max_tokens": self._max_tokens,
                "tools": tools,
                "messages": messages,
            }
            response = await self._client.messages.create(**request)
            record(response.usage.input_tokens, response.usage.output_tokens)
            content.extend(response.content)
            if response.stop_reason != "pause_turn":
                break
            messages.append({"role": "assistant", "content": response.content})
        return self._to_hits(content)

    @staticmethod
    def _to_hits(content: Sequence[Any]) -> list[SearchHit]:
        titles: dict[str, str] = {}
        cited: dict[str, list[str]] = defaultdict(list)
        errors: list[str] = []
        for block in content:
            if block.type == "web_search_tool_result":
                if not isinstance(block.content, list):  # error object, returned with HTTP 200
                    errors.append(str(block.content.error_code))
                    continue
                for result in block.content:
                    titles.setdefault(result.url, result.title)
            elif block.type == "text":
                for citation in block.citations or []:
                    if citation.type == "web_search_result_location":
                        cited[citation.url].append(citation.cited_text)
                        titles.setdefault(citation.url, citation.title or citation.url)
        if errors and not titles:  # a failed search only matters if nothing else came back
            raise RuntimeError(f"web search failed: {', '.join(sorted(set(errors)))}")
        return [
            SearchHit(title=title, url=url, snippet=" ".join(cited.get(url, [])) or title)
            for url, title in titles.items()
        ]
