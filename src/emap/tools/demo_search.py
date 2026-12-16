"""Zero-cost search tool: canned hits, no network."""

from __future__ import annotations

from collections.abc import Sequence

from emap.tools.search import SearchHit


class DemoSearchTool:
    async def search(self, query: str) -> Sequence[SearchHit]:
        return (
            SearchHit(
                title="Demo source A",
                url="https://example.com/demo/a",
                snippet=f"[demo] Canned result for: {query[:80]}",
            ),
            SearchHit(
                title="Demo source B",
                url="https://example.com/demo/b",
                snippet="[demo] A second canned result.",
            ),
        )
