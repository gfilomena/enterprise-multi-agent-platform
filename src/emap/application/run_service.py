"""Composition root: wires the real LLM, search tool, retry policy and checkpointer."""

from __future__ import annotations

import uuid
from dataclasses import dataclass

from anthropic import AsyncAnthropic
from langchain_core.runnables import RunnableConfig
from opentelemetry import trace

from emap.config import Settings
from emap.domain import Report
from emap.llm import ChatModel, RetryingChatModel, RetryPolicy
from emap.llm.anthropic_model import AnthropicChatModel
from emap.llm.demo import DemoChatModel
from emap.orchestration.graph import build_graph, default_workers
from emap.persistence import open_checkpointer
from emap.tools import SearchTool
from emap.tools.anthropic_search import AnthropicWebSearch
from emap.tools.demo_search import DemoSearchTool


@dataclass(frozen=True)
class RunResult:
    run_id: str
    report: Report


class RunService:
    def __init__(
        self,
        llm: ChatModel,
        search: SearchTool,
        settings: Settings,
        tracer: trace.Tracer | None = None,
    ) -> None:
        self._llm = llm
        self._search = search
        self._settings = settings
        self._tracer = tracer

    async def run(self, request: str, run_id: str | None = None) -> RunResult:
        """Start a new run; `run_id` doubles as the checkpoint thread id."""
        run_id = run_id or uuid.uuid4().hex
        return await self._invoke({"request": request}, run_id)

    async def resume(self, run_id: str) -> RunResult:
        """Continue an interrupted run from its last checkpoint."""
        return await self._invoke(None, run_id)

    async def _invoke(self, payload: dict[str, str] | None, run_id: str) -> RunResult:
        config: RunnableConfig = {"configurable": {"thread_id": run_id}}
        async with open_checkpointer(self._settings.checkpoint_url) as saver:
            graph = build_graph(
                self._llm,
                default_workers(self._llm, self._search),
                self._settings,
                checkpointer=saver,
                tracer=self._tracer,
            )
            out = await graph.ainvoke(payload, config)
        return RunResult(run_id=run_id, report=out["report"])


def build_run_service(settings: Settings | None = None) -> RunService:
    """Build the production wiring. Credentials resolve from `settings.llm_api_key`, else the
    SDK's own chain (ANTHROPIC_API_KEY, or a profile from `ant auth login`)."""
    settings = settings or Settings()
    if settings.llm_provider == "demo":
        return RunService(DemoChatModel(), DemoSearchTool(), settings)
    key = settings.llm_api_key.get_secret_value() if settings.llm_api_key else None
    client = AsyncAnthropic(api_key=key)
    llm = RetryingChatModel(
        AnthropicChatModel(
            client,
            settings.llm_model,
            max_tokens=settings.llm_max_tokens,
            fallbacks=settings.llm_fallbacks,
        ),
        RetryPolicy(
            max_attempts=settings.llm_max_attempts,
            base_delay_s=settings.llm_retry_base_delay_s,
            max_delay_s=settings.llm_retry_max_delay_s,
        ),
    )
    search = AnthropicWebSearch(client, settings.llm_model, max_uses=settings.search_max_uses)
    return RunService(llm, search, settings)
