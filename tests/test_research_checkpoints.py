from threading import Barrier

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.schemas.answers import SourceExcerpt
from app.schemas.research_workflow import ResearchAnswerResponse
from app.services.document_store import InMemoryDocumentStore
from app.services.pdf_reader import PageText
from app.services.profitability_research import research_profitability
from app.services.research import DriverEvidence
from app.services.research_checkpoints import build_checkpoint_graph, excerpt_on_page
from app.services.research_specialists import FinancialFindings, NarrativeFindings
from app.services.research_supervisor import SupervisorDecision, SupervisorRoute


def test_excerpt_truncation_markers_are_not_part_of_page_text() -> None:
    assert excerpt_on_page("…revenue was 100 million…", "Total revenue was 100 million in 2025.")
    assert not excerpt_on_page("…revenue was 200 million…", "Total revenue was 100 million.")
    assert not excerpt_on_page("…", "Total revenue was 100 million.")


@pytest.mark.parametrize("approved,expected", [(True, "approved"), (False, "rejected")])
def test_review_decision_is_saved(approved: bool, expected: str) -> None:
    store = InMemoryDocumentStore()
    document = store.add("report.pdf", [PageText(page_number=1, text="Revenue was 100 million.")])
    graph = build_checkpoint_graph(store, InMemorySaver())
    config = {"configurable": {"thread_id": "review-test"}}
    graph.invoke(
        {"document_id": document.document_id, "question": "Revenue", "request_review": True}, config
    )
    assert graph.get_state(config).next == ("review",)
    graph.invoke(Command(resume={"approved": approved, "reason": "Test review"}), config)
    snapshot = graph.get_state(config)
    assert not snapshot.next
    assert snapshot.values["outcome"] == expected
    assert snapshot.values["review_decision"]["approved"] is approved


def test_approval_cannot_resolve_missing_evidence(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryDocumentStore()
    document = store.add("report.pdf", [PageText(page_number=1, text="Revenue was 100 million.")])
    monkeypatch.setattr(
        "app.services.research_checkpoints.retrieve_sources",
        lambda *_: [SourceExcerpt(page_number=1, excerpt="Revenue was 200 million.")],
    )
    graph = build_checkpoint_graph(store, InMemorySaver())
    config = {"configurable": {"thread_id": "unresolved-test"}}
    graph.invoke({"document_id": document.document_id, "question": "Revenue"}, config)
    assert graph.get_state(config).next == ("review",)
    graph.invoke(Command(resume={"approved": True, "reason": "Reviewed"}), config)
    assert graph.get_state(config).values["outcome"] == "unresolved"


def test_approved_review_generates_and_saves_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryDocumentStore()
    document = store.add("report.pdf", [PageText(page_number=1, text="Revenue was 100 million.")])
    answer = ResearchAnswerResponse(
        answer="Revenue was 100 million.",
        found_evidence=True,
        sources=[],
        method="test",
        status="accepted",
    )
    monkeypatch.setattr("app.services.research_checkpoints.research_document", lambda *_: answer)
    graph = build_checkpoint_graph(store, InMemorySaver())
    config = {"configurable": {"thread_id": "answer-test"}}
    graph.invoke(
        {
            "document_id": document.document_id,
            "question": "Revenue",
            "request_review": True,
            "generate_answer": True,
        },
        config,
    )
    graph.invoke(Command(resume={"approved": True, "reason": "Checked"}), config)
    values = graph.get_state(config).values
    assert values["outcome"] == "approved"
    assert values["answer_result"]["answer"] == "Revenue was 100 million."


@pytest.mark.parametrize("invalid_route", [False, True])
def test_profitability_uses_specialists_after_approval(
    monkeypatch: pytest.MonkeyPatch, invalid_route: bool
) -> None:
    store = InMemoryDocumentStore()
    document = store.add("report.pdf", [PageText(page_number=1, text="Revenue was 100 million.")])
    calls: list[str] = []
    barrier = Barrier(2, timeout=5)
    monkeypatch.setattr(
        "app.services.research_checkpoints.retrieve_sources",
        lambda *_: [SourceExcerpt(page_number=1, excerpt="Revenue was 100 million.")],
    )

    def financial(doc, question):
        barrier.wait()
        calls.append("financial")
        return FinancialFindings(
            response=research_profitability([doc], question), reconciliations=[]
        )

    def prepare(doc, question):
        barrier.wait()
        calls.append("prepare")
        return DriverEvidence(pages=[])

    def narrative(doc, question, findings, evidence):
        calls.append("narrative")
        return NarrativeFindings(response=findings.response)

    monkeypatch.setattr("app.services.research_checkpoints.financial_analyst", financial)
    monkeypatch.setattr("app.services.research_checkpoints.prepare_narrative", prepare)
    monkeypatch.setattr("app.services.research_checkpoints.narrative_analyst", narrative)

    class TestSupervisor:
        def decide(self, question: str, available: list[SupervisorRoute]) -> SupervisorDecision:
            if invalid_route:
                return SupervisorDecision(next_agent="finish", objective="Invalid early finish")
            return SupervisorDecision(next_agent=available[0], objective="Test route")

    graph = build_checkpoint_graph(store, InMemorySaver(), TestSupervisor())
    config = {"configurable": {"thread_id": "specialists-test"}}
    graph.invoke(
        {
            "document_id": document.document_id,
            "question": "How has profitability changed?",
            "request_review": True,
            "generate_answer": True,
        },
        config,
    )
    assert calls == []
    graph.invoke(Command(resume={"approved": True, "reason": "Checked"}), config)
    values = graph.get_state(config).values
    assert set(calls[:2]) == {"financial", "prepare"}
    assert calls[2] == "narrative"
    assert "financial_findings" in values and "narrative_findings" in values
    assert "answer_result" in values
    assert values["supervisor_history"][0]["next_agent"] == "parallel"
    assert values["supervisor_history"][0]["fallback"] is invalid_route
    assert values["supervisor_history"][-1]["next_agent"] == "finish"
