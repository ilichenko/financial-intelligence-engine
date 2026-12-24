"""Per-request state and short-term memory for a research agent run."""

from dataclasses import dataclass, field

from openai.types.chat import ChatCompletionMessageParam

from app.schemas.research_agent import (
    AgentContext,
    AgentToolCall,
    AgentToolFailure,
    AgentToolObservation,
    ReportEvidenceResult,
)


@dataclass
class AgentRunState:
    """Keep one run's context, conversation, evidence and remaining turn budget."""

    context: AgentContext
    messages: list[ChatCompletionMessageParam]
    turn_limit: int
    turns_used: int = 0
    observations: list[AgentToolObservation] = field(default_factory=list)
    failures: list[AgentToolFailure] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.turn_limit < 1:
            raise ValueError("turn_limit must be at least one.")

    @property
    def remaining_turns(self) -> int:
        """Return the number of model decisions left in this request."""
        return self.turn_limit - self.turns_used

    def begin_turn(self) -> None:
        """Consume one model decision from the fixed run budget."""
        if self.remaining_turns < 1:
            raise ValueError("No agent turns remain.")
        self.turns_used += 1

    def record_observation(
        self,
        call: AgentToolCall,
        result: ReportEvidenceResult,
    ) -> None:
        """Save evidence and append the paired tool exchange to short-term memory."""
        observation = AgentToolObservation(call=call, result=result)
        self.observations.append(observation)
        self.messages.extend(_tool_exchange_messages(call, result.model_dump_json()))

    def record_failure(self, failure: AgentToolFailure) -> None:
        """Retain a safe failure category without storing exception text."""
        self.failures.append(failure)


def _tool_exchange_messages(
    call: AgentToolCall,
    result_json: str,
) -> list[ChatCompletionMessageParam]:
    """Format the model's call and Python's tool result for the next turn."""
    return [
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": call.call_id,
                    "type": "function",
                    "function": {
                        "name": call.name,
                        "arguments": call.arguments.model_dump_json(),
                    },
                }
            ],
        },
        {
            "role": "tool",
            "tool_call_id": call.call_id,
            "content": result_json,
        },
    ]
