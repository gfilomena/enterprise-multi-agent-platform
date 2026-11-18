"""Graph assembly. Dependencies are injected so tests can swap in fakes.

plan ──route──► worker ×N (parallel, via Send) ──► collect ──route──► worker ×M ...
          └──── (nothing ready) ────► finalize ◄──────────────┘
"""

from __future__ import annotations

from collections.abc import Mapping

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from emap.agents import Worker
from emap.agents.research import ResearchAgent
from emap.config import Settings
from emap.domain import AgentName
from emap.llm import ChatModel
from emap.orchestration.nodes import SupervisorNodes
from emap.orchestration.state import SupervisorState, WorkerInput
from emap.tools import SearchTool


def default_workers(llm: ChatModel, search: SearchTool) -> dict[AgentName, Worker]:
    return {AgentName.RESEARCH: ResearchAgent(llm, search)}


def build_graph(
    llm: ChatModel,
    workers: Mapping[AgentName, Worker],
    settings: Settings | None = None,
    checkpointer: BaseCheckpointSaver | None = None,  # type: ignore[type-arg]
) -> CompiledStateGraph:  # type: ignore[type-arg]
    nodes = SupervisorNodes(llm, workers, settings or Settings(_env_file=None))

    builder = StateGraph(SupervisorState)
    builder.add_node("plan", nodes.plan)
    builder.add_node("worker", nodes.worker, input_schema=WorkerInput)  # type: ignore[arg-type]
    builder.add_node("collect", nodes.collect)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", nodes.route, ["worker", "finalize"])
    builder.add_edge("worker", "collect")  # fan-in: collect runs once all workers are done
    builder.add_conditional_edges("collect", nodes.route, ["worker", "finalize"])
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)
