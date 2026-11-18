"""Graph assembly. Dependencies are injected so tests can swap in fakes."""

from __future__ import annotations

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from emap.agents.research import ResearchAgent
from emap.llm import ChatModel
from emap.orchestration.nodes import SupervisorNodes
from emap.orchestration.state import SupervisorState
from emap.tools import SearchTool


def build_graph(
    llm: ChatModel,
    search: SearchTool,
    checkpointer: BaseCheckpointSaver | None = None,  # type: ignore[type-arg]
) -> CompiledStateGraph:  # type: ignore[type-arg]
    nodes = SupervisorNodes(llm, ResearchAgent(llm, search))

    builder = StateGraph(SupervisorState)
    builder.add_node("plan", nodes.plan)
    builder.add_node("research", nodes.research)
    builder.add_node("finalize", nodes.finalize)

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "research")
    builder.add_edge("research", "finalize")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)
