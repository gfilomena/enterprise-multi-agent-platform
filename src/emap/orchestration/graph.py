"""Graph assembly. Dependencies are injected so tests can swap in fakes.

plan ──route──► worker ×N (parallel, via Send) ──► collect ──route──► worker ×M ...
          └──── (nothing ready) ────► finalize ◄──────────────┘
"""

from __future__ import annotations

from collections.abc import Mapping

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from opentelemetry import trace

from emap.agents import Worker
from emap.agents.analysis import AnalysisAgent
from emap.agents.research import ResearchAgent
from emap.agents.reviewer import ReviewerAgent
from emap.config import Settings
from emap.domain import AgentName
from emap.llm import ChatModel
from emap.orchestration.nodes import SupervisorNodes
from emap.orchestration.state import SupervisorState, WorkerInput
from emap.tools import SearchTool


def default_workers(llm: ChatModel, search: SearchTool) -> dict[AgentName, Worker]:
    return {
        AgentName.RESEARCH: ResearchAgent(llm, search),
        AgentName.ANALYSIS: AnalysisAgent(llm),
        AgentName.REVIEWER: ReviewerAgent(llm),
    }


def build_graph(
    llm: ChatModel,
    workers: Mapping[AgentName, Worker],
    settings: Settings | None = None,
    checkpointer: BaseCheckpointSaver | None = None,  # type: ignore[type-arg]
    tracer: trace.Tracer | None = None,
) -> CompiledStateGraph:  # type: ignore[type-arg]
    nodes = SupervisorNodes(llm, workers, settings or Settings(_env_file=None), tracer)

    builder = StateGraph(SupervisorState)
    builder.add_node("plan", nodes.plan)
    builder.add_node("worker", nodes.worker, input_schema=WorkerInput)  # type: ignore[arg-type]
    builder.add_node("collect", nodes.collect)
    builder.add_node("evaluate", nodes.evaluate)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "plan")
    builder.add_conditional_edges("plan", nodes.route_to_finalize, ["worker", "finalize"])
    builder.add_edge("worker", "collect")  # fan-in: collect runs once all workers are done
    builder.add_conditional_edges("collect", nodes.route_to_evaluate, ["worker", "evaluate"])
    builder.add_conditional_edges("evaluate", nodes.route_to_finalize, ["worker", "finalize"])
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)
