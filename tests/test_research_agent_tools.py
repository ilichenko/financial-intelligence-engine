import pytest

from app.schemas.answers import SourceExcerpt
from app.schemas.research_agent import (
    AgentContext,
    AgentToolCall,
    RetrieveReportEvidenceArguments,
)
from app.schemas.research_workflow import ResearchAnswerResponse
from app.services.document_store import Document, InMemoryDocumentStore
from app.services.pdf_reader import PageText
from app.services.research_agent_tools import (
    AgentToolAuthorizationError,
    AgentToolNotFoundError,
    ResearchAgentToolRegistry,
)


def test_profitability_tool_returns_deterministic_verified_result(monkeypatch) -> None:
    store = InMemoryDocumentStore()
    document = store.add("apple.pdf", [PageText(page_number=32, text="Revenue increased.")])
    context = AgentContext(
        question="How has profitability changed?", document_ids=[document.document_id]
    )
    call = AgentToolCall(
        call_id="profit-1",
        name="analyze_profitability",
        arguments=RetrieveReportEvidenceArguments(
            document_id=document.document_id, query=context.question
        ),
    )
    source = SourceExcerpt(page_number=32, excerpt="Revenue increased.")
    expected = ResearchAnswerResponse(
        answer="Revenue increased.",
        found_evidence=True,
        sources=[source],
        method="deterministic",
        status="accepted",
    )
    monkeypatch.setattr(
        "app.services.research_agent_tools.research_document", lambda document, question: expected
    )

    result = ResearchAgentToolRegistry(store).execute(context, call)

    assert result.verified_answer is not None
    assert result.verified_answer.answer == expected.answer
    assert result.analysis == expected.answer
    assert result.sources[0].page_number == 32


def test_registry_retrieves_page_linked_evidence_from_selected_report() -> None:
    store = InMemoryDocumentStore()
    document = store.add(
        "apple-annual-report.pdf",
        [PageText(page_number=32, text="Net sales increased during fiscal 2025.")],
    )
    context = AgentContext(
        question="What happened to net sales?", document_ids=[document.document_id]
    )
    tool_call = AgentToolCall(
        call_id="call-1",
        name="retrieve_report_evidence",
        arguments=RetrieveReportEvidenceArguments(
            document_id=document.document_id,
            query="net sales increase",
        ),
    )

    result = ResearchAgentToolRegistry(store).execute(context, tool_call)

    assert result.document_id == document.document_id
    assert result.filename == "apple-annual-report.pdf"
    assert result.sources[0].page_number == 32
    assert result.sources[0].document_id == document.document_id
    assert result.sources[0].filename == "apple-annual-report.pdf"
    assert "Net sales increased" in result.sources[0].excerpt


def test_registry_rejects_report_outside_user_selected_scope() -> None:
    store = InMemoryDocumentStore()
    selected = store.add("selected.pdf", [PageText(page_number=1, text="Revenue increased.")])
    unselected = store.add("unselected.pdf", [PageText(page_number=1, text="Revenue decreased.")])
    context = AgentContext(question="What changed?", document_ids=[selected.document_id])
    tool_call = AgentToolCall(
        call_id="call-2",
        name="retrieve_report_evidence",
        arguments=RetrieveReportEvidenceArguments(
            document_id=unselected.document_id,
            query="revenue change",
        ),
    )

    with pytest.raises(AgentToolAuthorizationError, match="not selected"):
        ResearchAgentToolRegistry(store).execute(context, tool_call)


def test_registry_reports_missing_selected_document() -> None:
    store = InMemoryDocumentStore()
    context = AgentContext(question="What changed?", document_ids=["missing-report"])
    tool_call = AgentToolCall(
        call_id="call-3",
        name="retrieve_report_evidence",
        arguments=RetrieveReportEvidenceArguments(
            document_id="missing-report",
            query="revenue change",
        ),
    )

    with pytest.raises(AgentToolNotFoundError, match="no longer available"):
        ResearchAgentToolRegistry(store).execute(context, tool_call)


def test_registry_forwards_limit_and_caps_returned_excerpts() -> None:
    store = InMemoryDocumentStore()
    document = store.add("report.pdf", [PageText(page_number=1, text="Revenue.")])
    context = AgentContext(question="Find revenue.", document_ids=[document.document_id])
    tool_call = AgentToolCall(
        call_id="call-4",
        name="retrieve_report_evidence",
        arguments=RetrieveReportEvidenceArguments(
            document_id=document.document_id,
            query="revenue",
            limit=3,
        ),
    )
    observed_limits: list[int] = []

    def retrieve(_document: Document, _query: str, limit: int) -> list[SourceExcerpt]:
        observed_limits.append(limit)
        return [SourceExcerpt(page_number=page, excerpt="Revenue") for page in range(1, 7)]

    result = ResearchAgentToolRegistry(store, evidence_retriever=retrieve).execute(
        context, tool_call
    )

    assert observed_limits == [3]
    assert len(result.sources) == 3
