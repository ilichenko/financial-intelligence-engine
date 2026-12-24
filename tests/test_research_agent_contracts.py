import pytest
from pydantic import ValidationError

from app.schemas.research_agent import AgentContext, AgentToolCall, RetrieveReportEvidenceArguments


def test_agent_context_requires_distinct_user_selected_reports() -> None:
    context = AgentContext(question="What changed?", document_ids=["report-a", "report-b"])

    assert context.document_ids == ["report-a", "report-b"]

    with pytest.raises(ValidationError, match="distinct report IDs"):
        AgentContext(question="What changed?", document_ids=["report-a", "report-a"])


@pytest.mark.parametrize("limit", [0, 6])
def test_retrieval_tool_call_rejects_out_of_range_result_limit(limit: int) -> None:
    with pytest.raises(ValidationError):
        RetrieveReportEvidenceArguments(
            document_id="report-a",
            query="revenue change",
            limit=limit,
        )


def test_retrieval_tool_call_accepts_only_the_allowlisted_tool_name() -> None:
    with pytest.raises(ValidationError):
        AgentToolCall.model_validate(
            {
                "name": "delete_report",
                "arguments": {"document_id": "report-a", "query": "delete this report"},
            }
        )


def test_retrieval_tool_call_has_a_small_default_result_limit() -> None:
    call = RetrieveReportEvidenceArguments(
        document_id="report-a",
        query="revenue change",
    )

    assert call.limit == 5


def test_model_tool_call_arguments_do_not_include_the_tool_name() -> None:
    call = AgentToolCall.model_validate(
        {
            "call_id": "call-valid",
            "name": "retrieve_report_evidence",
            "arguments": {"document_id": "report-a", "query": "revenue change"},
        }
    )

    assert call.name == "retrieve_report_evidence"
    assert call.arguments.document_id == "report-a"
