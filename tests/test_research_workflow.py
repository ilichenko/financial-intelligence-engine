from app.schemas.answers import AnswerResponse, SourceExcerpt
from app.schemas.research_workflow import ResearchContext
from app.services.document_store import Document
from app.services.pdf_reader import PageText
from app.services.research_workflow import run_report_research


def test_report_research_trace_shows_evidence_and_verification_decisions() -> None:
    document = Document(
        document_id="report-1",
        filename="annual-report.pdf",
        pages=[PageText(page_number=42, text="Net sales were $416 million.")],
        company_name="Example Co",
        filing_type="10-K",
        fiscal_year="2025",
    )
    source = SourceExcerpt(
        page_number=42,
        excerpt="Net sales were $416 million.",
        document_id="report-1",
        filename="annual-report.pdf",
    )
    answer_inputs: list[tuple[str, list[SourceExcerpt]]] = []

    def answer_question(question, sources, tables):
        answer_inputs.append((question, sources))
        assert tables == []
        return AnswerResponse(
            answer="Net sales were $416 million.",
            found_evidence=True,
            sources=[source],
            method="verified test answer",
        )

    result = run_report_research(
        document,
        ResearchContext(question="What were net sales in 2025?", document_ids=["report-1"]),
        retrieve_evidence=lambda: [source, source],
        answer_question=answer_question,
    )

    assert result.status == "accepted"
    assert [entry.stage for entry in result.trace] == [
        "retrieval",
        "answer",
        "verification",
    ]
    assert [entry.decision for entry in result.trace] == [
        "continue",
        "continue",
        "accept",
    ]
    assert result.trace[0].evidence_pages == [42]
    assert result.trace[-1].evidence_pages == [42]
    assert "Retrieved 2 evidence excerpts" in result.trace[0].reason
    assert "passed" in result.trace[-1].reason
    assert answer_inputs[0][0] == "What were net sales in 2025?"
    assert "company=Example Co" in answer_inputs[0][1][0].excerpt


def test_report_research_stops_drafting_when_retrieval_returns_no_evidence() -> None:
    document = Document(
        document_id="report-1",
        filename="annual-report.pdf",
        pages=[PageText(page_number=1, text="")],
    )

    def should_not_answer(*_args):
        raise AssertionError("Answer stage must be skipped when retrieval is empty.")

    result = run_report_research(
        document,
        ResearchContext(question="What is the outlook?", document_ids=["report-1"]),
        retrieve_evidence=lambda: [],
        answer_question=should_not_answer,
    )

    assert result.status == "rejected"
    assert [entry.decision for entry in result.trace] == ["stop", "skip", "reject"]
    assert "No evidence was retrieved" in result.trace[0].reason
    assert "skipped" in result.trace[1].reason


def test_report_research_records_failed_verifier_repair_and_rejects_answer() -> None:
    document = Document(
        document_id="report-1",
        filename="annual-report.pdf",
        pages=[PageText(page_number=42, text="Net sales were $416 million.")],
    )
    source = SourceExcerpt(
        page_number=42,
        excerpt="Net sales were $416 million.",
        document_id="report-1",
        filename="annual-report.pdf",
    )

    result = run_report_research(
        document,
        ResearchContext(question="What were net sales?", document_ids=["report-1"]),
        retrieve_evidence=lambda: [source],
        answer_question=lambda *_args: AnswerResponse(
            answer="The generated answer could not be verified.",
            found_evidence=False,
            sources=[source],
            method="verifier-directed repair attempted; repair still unverified",
        ),
    )

    assert result.status == "rejected"
    assert [entry.stage for entry in result.trace] == [
        "retrieval",
        "answer",
        "answer",
        "verification",
    ]
    assert [entry.decision for entry in result.trace] == [
        "continue",
        "retry",
        "continue",
        "reject",
    ]
    assert result.trace[1].evidence_pages == [42]
    assert "one repair was attempted" in result.trace[1].reason
    assert result.trace[-1].evidence_pages == [42]
    assert "did not pass evidence verification" in result.trace[-1].reason
