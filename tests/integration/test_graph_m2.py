from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver

from emap.domain import AgentName, Evidence, Plan, ResearchResult, TaskSpec
from emap.llm import FakeChatModel
from emap.orchestration.graph import build_graph, default_workers
from emap.orchestration.nodes import FinalSummary
from emap.tools import FakeSearchTool, SearchHit

HIT = SearchHit(title="T", url="http://x", snippet="s")


def plan_of(*tasks: TaskSpec) -> Plan:
    return Plan(tasks=tasks)


def research_task(id_: str) -> TaskSpec:
    return TaskSpec(id=id_, agent=AgentName.RESEARCH, goal=f"goal {id_}")


async def test_happy_path_plan_research_finalize() -> None:
    llm, search = FakeChatModel(), FakeSearchTool([HIT])
    llm.enqueue(plan_of(research_task("a"), research_task("b")))
    llm.enqueue(ResearchResult(evidence=(Evidence(id="e1", summary="fact 1"),)))
    llm.enqueue(ResearchResult(evidence=(Evidence(id="e2", summary="fact 2"),)))
    llm.enqueue(FinalSummary(summary="two facts"))

    out = await build_graph(llm, default_workers(llm, search)).ainvoke({"request": "what is X?"})

    assert out["report"].summary == "two facts"
    assert out["report"].failed_tasks == ()
    assert set(out["results"]) == {"a", "b"}
    assert sorted(search.queries) == ["goal a", "goal b"]


async def test_failed_research_is_reported_not_raised() -> None:
    llm = FakeChatModel()
    llm.enqueue(plan_of(research_task("a")))

    out = await build_graph(
        llm, default_workers(llm, FakeSearchTool(error=TimeoutError("x")))
    ).ainvoke({"request": "q"})

    assert out["report"].failed_tasks == ("a",)
    assert out["report"].summary == "No evidence could be collected."


async def test_unimplemented_agent_is_marked_failed() -> None:
    llm = FakeChatModel()
    llm.enqueue(plan_of(TaskSpec(id="an", agent=AgentName.ANALYSIS, goal="g")))

    workers = {AgentName.RESEARCH: default_workers(llm, FakeSearchTool())[AgentName.RESEARCH]}
    out = await build_graph(llm, workers).ainvoke({"request": "q"})

    assert out["report"].failed_tasks == ("an",)
    assert "not implemented" in (out["results"]["an"].error or "")


async def test_checkpointer_persists_final_state_per_thread() -> None:
    llm = FakeChatModel()
    llm.enqueue(plan_of(research_task("a")))
    llm.enqueue(ResearchResult(evidence=(Evidence(id="e", summary="f"),)))
    llm.enqueue(FinalSummary(summary="done"))
    graph = build_graph(
        llm, default_workers(llm, FakeSearchTool([HIT])), checkpointer=InMemorySaver()
    )
    config: RunnableConfig = {"configurable": {"thread_id": "run-1"}}

    await graph.ainvoke({"request": "q"}, config)
    snapshot = await graph.aget_state(config)

    assert snapshot.values["report"].summary == "done"
    assert snapshot.next == ()
