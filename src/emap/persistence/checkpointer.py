"""Checkpointer factory. The graph only knows BaseCheckpointSaver; the backend is config."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver


@asynccontextmanager
async def open_checkpointer(url: str) -> AsyncIterator[BaseCheckpointSaver[Any]]:
    """`memory` (tests/dev) or `sqlite:///path.db` (durable, single node).
    Postgres is deliberately not wired yet: it arrives with the API/persistence phase."""
    if url == "memory":
        yield InMemorySaver()
    elif url.startswith("sqlite:///"):
        async with AsyncSqliteSaver.from_conn_string(url.removeprefix("sqlite:///")) as saver:
            yield saver
    else:
        raise ValueError(f"unsupported checkpoint url {url!r} (use 'memory' or 'sqlite:///...')")
