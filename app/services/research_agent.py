"""Run one bounded observe-decide-execute loop for report research."""

import os
from time import monotonic
from typing import Final, Literal, Protocol

from openai.types.chat import ChatCompletionMessageParam

from app.schemas.answers import AnswerResponse
from app.schemas.research_agent import (
    AgentContext,
    AgentLoopResult,
    AgentModelDecision,
    AgentToolCall,
    AgentToolFailure,
    AgentToolObservation,
    RetrieveReportEvidenceArguments,
)
from app.services.answer_validation import ModelAnswer, _build_answer
from app.services.metric_matching import is_risk_question, metric_matches_question
from app.services.profitability_research import is_profitability_question
from app.services.progress import announce
from app.services.research_agent_model import AGENT_SYSTEM_PROMPT, AgentModelError, LocalAgentModel
from app.services.research_agent_state import AgentRunState
from app.services.research_agent_tools import (
    AgentToolAuthorizationError,
    AgentToolError,
    AgentToolNotFoundError,
    ResearchAgentToolRegistry,
)

MAX_AGENT_TURNS: Final[int] = 4
MAX_AGENT_TOOL_CALLS: Final[int] = 3
MAX_AGENT_RUNTIME_SECONDS: Final[float] = 180.0


class AgentModel(Protocol):
    """Model behavior needed by the agent loop."""

    def decide(self, messages: list[ChatCompletionMessageParam]) -> AgentModelDecision:
        """Return one validated tool call or final answer."""
        ...


def run_research_agent(
    context: AgentContext,
    tools: ResearchAgentToolRegistry,
    model: AgentModel | None = None,
    max_turns: int = MAX_AGENT_TURNS,
    max_tool_calls: int = MAX_AGENT_TOOL_CALLS,
    max_runtime_seconds: float = MAX_AGENT_RUNTIME_SECONDS,
) -> AgentLoopResult:
    """Run model and read-only tools until answer, error, or turn limit."""
    agent_model = model or LocalAgentModel()
    if max_tool_calls < 0:
        raise ValueError("max_tool_calls must not be negative.")
    if max_runtime_seconds <= 0:
        raise ValueError("max_runtime_seconds must be positive.")
    deadline = monotonic() + max_runtime_seconds
    state = AgentRunState(
        context=context, messages=_initial_messages(context), turn_limit=max_turns
    )
    planned_call = _planned_report_call(context) if model is None else None

    while state.remaining_turns:
        if monotonic() >= deadline:
            return AgentLoopResult(
                status="time_limit",
                observations=state.observations,
                failures=state.failures,
                turns=state.turns_used,
            )
        announce(f"Agent turn {state.turns_used + 1} · Selecting the next action")
        state.begin_turn()
        try:
            decision = (
                AgentModelDecision(tool_call=planned_call)
                if planned_call is not None and state.turns_used == 1
                else agent_model.decide(state.messages)
            )
        except AgentModelError:
            state.record_failure(
                AgentToolFailure(call_id=f"model-turn-{state.turns_used}", reason="tool_error")
            )
            return AgentLoopResult(
                status="tool_error",
                observations=state.observations,
                failures=state.failures,
                turns=state.turns_used,
            )
        if monotonic() >= deadline:
            return AgentLoopResult(
                status="time_limit",
                observations=state.observations,
                failures=state.failures,
                turns=state.turns_used,
            )
        if decision.final_answer is not None:
            announce("Checking the draft against retrieved evidence")
            verified = _verify_draft(context.question, state.observations, decision.final_evidence)
            return AgentLoopResult(
                status="completed",
                final_answer=decision.final_answer,
                verified_answer=verified,
                observations=state.observations,
                failures=state.failures,
                turns=state.turns_used,
            )

        if state.remaining_turns == 0:
            return AgentLoopResult(
                status="turn_limit",
                observations=state.observations,
                failures=state.failures,
                turns=state.turns_used,
            )

        call = decision.tool_call
        if call is None:
            raise RuntimeError("Validated agent decision had no action.")
        if len(state.observations) >= max_tool_calls:
            return AgentLoopResult(
                status="turn_limit",
                observations=state.observations,
                failures=state.failures,
                turns=state.turns_used,
            )
        try:
            announce(f"Running {call.name.replace('_', ' ')}")
            result = tools.execute(context, call)
        except AgentToolError as error:
            state.record_failure(
                AgentToolFailure(call_id=call.call_id, reason=_failure_reason(error))
            )
            return AgentLoopResult(
                status="tool_error",
                observations=state.observations,
                failures=state.failures,
                turns=state.turns_used,
            )
        if monotonic() >= deadline:
            return AgentLoopResult(
                status="time_limit",
                observations=state.observations,
                failures=state.failures,
                turns=state.turns_used,
            )

        state.record_observation(call, result)
        if result.verified_answer is not None:
            return AgentLoopResult(
                status="completed",
                final_answer=result.verified_answer.answer,
                verified_answer=result.verified_answer,
                workflow_result=result.workflow_result,
                observations=state.observations,
                failures=state.failures,
                turns=state.turns_used,
            )

    raise RuntimeError("Agent loop exited without a result.")


def _planned_report_call(context: AgentContext) -> AgentToolCall | None:
    """Use existing workflows for clear single-report tasks before asking the model."""
    if len(context.document_ids) != 1:
        return None
    question = context.question
    if is_profitability_question(question):
        name: Literal["analyze_profitability", "answer_report_question"] = "analyze_profitability"
    elif (
        os.getenv("AI_PROVIDER", "extractive").strip().lower() == "extractive"
        or is_risk_question(question)
        or any(
            metric_matches_question(question, metric)
            for metric in (
                "net sales",
                "total assets",
                "total liabilities",
                "research and development",
                "operating income",
                "net income",
                "cost of sales",
            )
        )
        or "main business" in question.casefold()
    ):
        name = "answer_report_question"
    else:
        return None
    return AgentToolCall(
        call_id="planned-report-task",
        name=name,
        arguments=RetrieveReportEvidenceArguments(
            document_id=context.document_ids[0], query=question
        ),
    )


def _verify_draft(
    question: str,
    observations: list[AgentToolObservation],
    draft: ModelAnswer | None,
) -> AnswerResponse:
    sources = [source for observation in observations for source in observation.result.sources]
    unique_sources = list(
        {
            (source.document_id, source.page_number, source.excerpt): source for source in sources
        }.values()
    )
    if draft is None:
        raise ValueError("Agent final answer is missing structured evidence.")
    return _build_answer(
        draft,
        unique_sources,
        "native Python agent + independent evidence verification",
        question,
        require_claim_evidence=True,
    )


def _failure_reason(
    error: AgentToolError,
) -> Literal["authorization", "report_missing", "tool_error"]:
    if isinstance(error, AgentToolAuthorizationError):
        return "authorization"
    if isinstance(error, AgentToolNotFoundError):
        return "report_missing"
    return "tool_error"


def _initial_messages(context: AgentContext) -> list[ChatCompletionMessageParam]:
    selected_ids = ", ".join(context.document_ids)
    user_message = (
        f"Research question: {context.question}\nSelected report IDs you may search: {selected_ids}"
    )
    return [
        {"role": "system", "content": AGENT_SYSTEM_PROMPT},
        {"role": "user", "content": user_message},
    ]
