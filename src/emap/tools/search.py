"""Search tool contract. Tool output is UNTRUSTED data (prompt-injection surface)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict


class SearchHit(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    title: str
    url: str
    snippet: str


class SearchTool(Protocol):
    async def search(self, query: str) -> Sequence[SearchHit]: ...


class FakeSearchTool:
    """Deterministic tool for tests: fixed hits, or a fixed failure."""

    def __init__(self, hits: Sequence[SearchHit] = (), error: Exception | None = None) -> None:
        self._hits = tuple(hits)
        self._error = error
        self.queries: list[str] = []

    async def search(self, query: str) -> Sequence[SearchHit]:
        self.queries.append(query)
        if self._error is not None:
            raise self._error
        return self._hits
