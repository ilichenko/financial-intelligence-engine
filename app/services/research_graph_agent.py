"""LangGraph version of the bounded Milestone 16 research agent."""

from collections.abc import Hashable
from time import monotonic
from typing import Final, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from app.schemas.research_agent import (
    AgentContext,
    AgentLoopResult,
    AgentModelDecision,
    AgentToolCall,
    AgentToolFailure,
)
from app.services.observability import timed
from app.services.research_agent import (
    MAX_AGENT_RUNTIME_SECONDS,
    MAX_AGENT_TOOL_CALLS,
    MAX_AGENT_TURNS,
    AgentModel,
    _failure_reason,
    _initial_messages,
    _planned_report_call,
    _verify_draft,
)
from app.services.research_agent_model import (
    AgentModelError,
    AgentModelUnavailableError,
    LocalAgentModel,
)
from app.services.research_agent_state import AgentRunState
from app.services.research_agent_tools import AgentToolError, ResearchAgentToolRegistry

MAX_MODEL_RETRIES: Final[int] = 1
Route = Literal["decide", "execute", "end"]


class GraphAgentState(TypedDict, total=False):
    """Working state for one in-memory graph invocation."""

    run: AgentRunState
    deadline: float
    decision: AgentModelDecision
    planned_call: AgentToolCall | None
    result: AgentLoopResult
    route: Route
    model_retries: int


def build_agent_graph(
    tools: ResearchAgentToolRegistry,
    model: AgentModel,
    max_tool_calls: int = MAX_AGENT_TOOL_CALLS,
) -> CompiledStateGraph[GraphAgentState, None, GraphAgentState, GraphAgentState]:
    """Compile an agent graph using the existing model and tool interfaces."""
    if max_tool_calls < 0:
        raise ValueError("max_tool_calls must not be negative.")

    def finish(state: GraphAgentState, status: str) -> AgentLoopResult:
        run = state["run"]
        if status == "time_limit":
            return AgentLoopResult(
                status="time_limit",
                observations=run.observations,
                failures=run.failures,
                turns=run.turns_used,
            )
        if status == "tool_error":
            return AgentLoopResult(
                status="tool_error",
                observations=run.observations,
                failures=run.failures,
                turns=run.turns_used,
            )
        return AgentLoopResult(
            status="turn_limit",
            observations=run.observations,
            failures=run.failures,
            turns=run.turns_used,
        )

    def decide(state: GraphAgentState) -> GraphAgentState:
        run = state["run"]
        if monotonic() >= state["deadline"]:
            return {"result": finish(state, "time_limit"), "route": "end"}
        run.begin_turn()
        try:
            planned = state.get("planned_call")
            decision = (
                AgentModelDecision(tool_call=planned)
                if planned is not None and run.turns_used == 1
                else model.decide(run.messages)
            )
        except AgentModelUnavailableError:
            retries = state.get("model_retries", 0)
            if (
                retries < MAX_MODEL_RETRIES
                and run.remaining_turns
                and monotonic() < state["deadline"]
            ):
                return {"model_retries": retries + 1, "route": "decide"}
            run.record_failure(
                AgentToolFailure(call_id=f"model-turn-{run.turns_used}", reason="tool_error")
            )
            return {"result": finish(state, "tool_error"), "route": "end"}
        except AgentModelError:
            run.record_failure(
                AgentToolFailure(call_id=f"model-turn-{run.turns_used}", reason="tool_error")
            )
            return {"result": finish(state, "tool_error"), "route": "end"}
        if monotonic() >= state["deadline"]:
            return {"result": finish(state, "time_limit"), "route": "end"}
        if decision.final_answer is not None:
            verified = _verify_draft(
                run.context.question, run.observations, decision.final_evidence
            )
            return {
                "route": "end",
                "result": AgentLoopResult(
                    status="completed",
                    final_answer=decision.final_answer,
                    verified_answer=verified,
                    observations=run.observations,
                    failures=run.failures,
                    turns=run.turns_used,
                ),
            }
        if not run.remaining_turns or len(run.observations) >= max_tool_calls:
            return {"result": finish(state, "turn_limit"), "route": "end"}
        return {"decision": decision, "route": "execute"}

    def execute(state: GraphAgentState) -> GraphAgentState:
        run = state["run"]
        call = state["decision"].tool_call
        if call is None:
            raise RuntimeError("Validated agent decision had no action.")
        try:
            with timed("agent_tool"):
                result = tools.execute(run.context, call)
        except AgentToolError as error:
            run.record_failure(
                AgentToolFailure(call_id=call.call_id, reason=_failure_reason(error))
            )
            return {"result": finish(state, "tool_error"), "route": "end"}
        if monotonic() >= state["deadline"]:
            return {"result": finish(state, "time_limit"), "route": "end"}
        run.record_observation(call, result)
        if result.verified_answer is not None:
            return {
                "route": "end",
                "result": AgentLoopResult(
                    status="completed",
                    final_answer=result.verified_answer.answer,
                    verified_answer=result.verified_answer,
                    workflow_result=result.workflow_result,
                    observations=run.observations,
                    failures=run.failures,
                    turns=run.turns_used,
                ),
            }
        return {"route": "decide"}

    def next_route(state: GraphAgentState) -> Route:
        return state["route"]

    graph = StateGraph(GraphAgentState)
    graph.add_node("decide", decide)
    graph.add_node("execute", execute)
    graph.add_edge(START, "decide")
    routes: dict[Hashable, str] = {"end": END, "execute": "execute", "decide": "decide"}
    graph.add_conditional_edges("decide", next_route, routes)
    graph.add_conditional_edges("execute", next_route, routes)
    return graph.compile()


def run_graph_agent(
    context: AgentContext,
    tools: ResearchAgentToolRegistry,
    model: AgentModel | None = None,
    max_turns: int = MAX_AGENT_TURNS,
    max_tool_calls: int = MAX_AGENT_TOOL_CALLS,
    max_runtime_seconds: float = MAX_AGENT_RUNTIME_SECONDS,
) -> AgentLoopResult:
    """Run the graph with the same limits and planning as the native agent."""
    if max_runtime_seconds <= 0:
        raise ValueError("max_runtime_seconds must be positive.")
    run = AgentRunState(context=context, messages=_initial_messages(context), turn_limit=max_turns)
    graph = build_agent_graph(tools, model or LocalAgentModel(), max_tool_calls)
    result = graph.invoke(
        {
            "run": run,
            "deadline": monotonic() + max_runtime_seconds,
            "planned_call": _planned_report_call(context) if model is None else None,
        },
        config={"recursion_limit": 2 * max_turns + 2},
    )
    outcome = result["result"]
    if not isinstance(outcome, AgentLoopResult):
        raise TypeError("The research graph did not return an agent result.")
    return outcome
