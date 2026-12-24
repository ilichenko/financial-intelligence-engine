import json
from unittest.mock import Mock, patch

import pytest

from app.schemas.research_agent import AgentToolCall
from app.services.research_agent_model import (
    AGENT_TOOLS,
    InvalidAgentModelResponseError,
    LocalAgentModel,
)


def _mock_model_response(
    *, tool_calls: list[Mock] | None = None, content: str | None = None
) -> Mock:
    response = Mock()
    message = Mock()
    message.tool_calls = tool_calls
    message.content = content
    response.choices = [Mock(message=message)]
    return response


def _mock_function_call(name: str, arguments: str) -> Mock:
    call = Mock()
    call.id = "call-test"
    call.type = "function"
    call.function.name = name
    call.function.arguments = arguments
    return call


def test_local_agent_model_sends_tool_schema_and_validates_tool_call() -> None:
    response = _mock_model_response(
        tool_calls=[
            _mock_function_call(
                "retrieve_report_evidence",
                json.dumps({"document_id": "report-a", "query": "revenue growth", "limit": 4}),
            )
        ]
    )
    with patch("app.services.research_agent_model.OpenAI") as openai:
        openai.return_value.chat.completions.create.return_value = response
        decision = LocalAgentModel().decide([{"role": "user", "content": "Find revenue evidence."}])

    assert decision.tool_call == AgentToolCall.model_validate(
        {
            "call_id": "call-test",
            "name": "retrieve_report_evidence",
            "arguments": {"document_id": "report-a", "query": "revenue growth", "limit": 4},
        }
    )
    request = openai.return_value.chat.completions.create.call_args.kwargs
    assert request["tools"] == AGENT_TOOLS
    assert request["tool_choice"] == "auto"


def test_local_agent_model_returns_nonempty_final_answer() -> None:
    import json

    content = json.dumps(
        {
            "can_answer": False,
            "answer": "I cannot answer without report evidence.",
            "cited_pages": [],
            "numeric_evidence": [],
            "claim_evidence": [],
        }
    )
    with patch("app.services.research_agent_model.OpenAI") as openai:
        openai.return_value.chat.completions.create.return_value = _mock_model_response(
            content=content
        )
        decision = LocalAgentModel().decide([{"role": "user", "content": "Answer this."}])

    assert decision.final_answer == "I cannot answer without report evidence."
    assert decision.tool_call is None


def test_local_agent_model_abstains_on_truncated_final_json() -> None:
    with patch("app.services.research_agent_model.OpenAI") as openai:
        openai.return_value.chat.completions.create.return_value = _mock_model_response(
            content='{"can_answer":true,"answer":"truncated'
        )
        decision = LocalAgentModel().decide([{"role": "user", "content": "Answer this."}])
    assert decision.final_evidence is not None
    assert decision.final_evidence.can_answer is False


@pytest.mark.parametrize(
    ("tool_name", "arguments"),
    [
        ("delete_report", '{"document_id":"report-a","query":"revenue"}'),
        ("retrieve_report_evidence", "not-json"),
    ],
)
def test_local_agent_model_rejects_invalid_tool_call(tool_name: str, arguments: str) -> None:
    response = _mock_model_response(tool_calls=[_mock_function_call(tool_name, arguments)])
    with patch("app.services.research_agent_model.OpenAI") as openai:
        openai.return_value.chat.completions.create.return_value = response

        with pytest.raises(InvalidAgentModelResponseError):
            LocalAgentModel().decide([{"role": "user", "content": "Find evidence."}])


def test_local_agent_model_caps_excessive_retrieval_limit() -> None:
    response = _mock_model_response(
        tool_calls=[
            _mock_function_call(
                "retrieve_report_evidence", '{"document_id":"report-a","query":"revenue","limit":9}'
            )
        ]
    )
    with patch("app.services.research_agent_model.OpenAI") as openai:
        openai.return_value.chat.completions.create.return_value = response
        decision = LocalAgentModel().decide([{"role": "user", "content": "Find evidence."}])
    assert decision.tool_call is not None
    assert decision.tool_call.arguments.limit == 5


def test_local_agent_model_rejects_multiple_tool_calls_in_one_turn() -> None:
    response = _mock_model_response(
        tool_calls=[
            _mock_function_call(
                "retrieve_report_evidence",
                '{"document_id":"report-a","query":"revenue"}',
            ),
            _mock_function_call(
                "retrieve_report_evidence",
                '{"document_id":"report-b","query":"revenue"}',
            ),
        ]
    )
    with patch("app.services.research_agent_model.OpenAI") as openai:
        openai.return_value.chat.completions.create.return_value = response

        with pytest.raises(InvalidAgentModelResponseError, match="exactly one tool"):
            LocalAgentModel().decide([{"role": "user", "content": "Find evidence."}])


def test_local_agent_model_rejects_empty_response() -> None:
    with patch("app.services.research_agent_model.OpenAI") as openai:
        openai.return_value.chat.completions.create.return_value = _mock_model_response()

        with pytest.raises(
            InvalidAgentModelResponseError, match="neither a tool call nor an answer"
        ):
            LocalAgentModel().decide([{"role": "user", "content": "Find evidence."}])
