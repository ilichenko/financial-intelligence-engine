from openai.types.chat import ChatCompletionMessageParam

from app.schemas.research_agent import (
    AgentContext,
    AgentModelDecision,
    AgentToolCall,
    RetrieveReportEvidenceArguments,
)
from app.services.answer_validation import ModelAnswer
from app.services.document_store import InMemoryDocumentStore
from app.services.pdf_reader import PageText
from app.services.research_agent import run_research_agent
from app.services.research_agent_model import AgentModelUnavailableError
from app.services.research_agent_tools import ResearchAgentToolRegistry
from app.services.research_graph_agent import run_graph_agent


class TwoTurnModel:
    def decide(self, messages: list[ChatCompletionMessageParam]) -> AgentModelDecision:
        if not any(message["role"] == "tool" for message in messages):
            return AgentModelDecision(
                tool_call=AgentToolCall(
                    call_id="search",
                    name="retrieve_report_evidence",
                    arguments=RetrieveReportEvidenceArguments(
                        document_id="report", query="revenue"
                    ),
                )
            )
        draft = ModelAnswer(
            can_answer=False,
            answer="Insufficient evidence.",
            cited_pages=[],
            numeric_evidence=[],
            claim_evidence=[],
        )
        return AgentModelDecision(final_answer=draft.answer, final_evidence=draft)


def test_graph_and_native_agent_complete_same_two_turn_run(monkeypatch) -> None:
    store = InMemoryDocumentStore()
    document = store.add("report.pdf", [PageText(page_number=1, text="Revenue was 100 million.")])
    # Use the store-generated identifier for both runs.
    call = AgentToolCall(
        call_id="search",
        name="retrieve_report_evidence",
        arguments=RetrieveReportEvidenceArguments(
            document_id=document.document_id, query="revenue"
        ),
    )

    class ReportModel(TwoTurnModel):
        def decide(self, messages: list[ChatCompletionMessageParam]) -> AgentModelDecision:
            decision = super().decide(messages)
            return AgentModelDecision(tool_call=call) if decision.tool_call else decision

    context = AgentContext(question="What was revenue?", document_ids=[document.document_id])
    tools = ResearchAgentToolRegistry(store)
    native = run_research_agent(context, tools, ReportModel())
    graph = run_graph_agent(context, tools, ReportModel())
    assert graph == native
    assert graph.turns == 2
    assert len(graph.observations) == 1


def test_graph_stops_at_turn_limit() -> None:
    store = InMemoryDocumentStore()
    document = store.add("report.pdf", [])
    result = run_graph_agent(
        AgentContext(question="What was revenue?", document_ids=[document.document_id]),
        ResearchAgentToolRegistry(store),
        TwoTurnModel(),
        max_turns=1,
    )
    assert result.status == "turn_limit"
    assert not result.observations


def test_graph_retries_unavailable_model_once() -> None:
    class FlakyModel:
        def __init__(self) -> None:
            self.calls = 0

        def decide(self, messages: list[ChatCompletionMessageParam]) -> AgentModelDecision:
            self.calls += 1
            if self.calls == 1:
                raise AgentModelUnavailableError("Temporarily unavailable")
            draft = ModelAnswer(
                can_answer=False,
                answer="Insufficient evidence.",
                cited_pages=[],
                numeric_evidence=[],
                claim_evidence=[],
            )
            return AgentModelDecision(final_answer=draft.answer, final_evidence=draft)

    store = InMemoryDocumentStore()
    document = store.add("report.pdf", [])
    model = FlakyModel()
    result = run_graph_agent(
        AgentContext(question="What was revenue?", document_ids=[document.document_id]),
        ResearchAgentToolRegistry(store),
        model,
    )
    assert result.status == "completed"
    assert model.calls == 2
    assert result.turns == 2


def test_graph_stops_after_retry_fails() -> None:
    class UnavailableModel:
        def decide(self, messages: list[ChatCompletionMessageParam]) -> AgentModelDecision:
            raise AgentModelUnavailableError("Unavailable")

    store = InMemoryDocumentStore()
    document = store.add("report.pdf", [])
    result = run_graph_agent(
        AgentContext(question="What was revenue?", document_ids=[document.document_id]),
        ResearchAgentToolRegistry(store),
        UnavailableModel(),
    )
    assert result.status == "tool_error"
    assert result.turns == 2
    assert len(result.failures) == 1
