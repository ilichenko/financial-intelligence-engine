from pathlib import Path

import pytest

from app.services.document_store import Document
from app.services.financial_table_parser import FinancialTableRow, PositionedYearTable
from app.services.pdf_reader import PageText, extract_pdf_pages
from app.services.profitability_research import (
    is_profitability_question,
    research_profitability,
)


def _document(
    document_id: str, filename: str, company: str, revenue_2024: str, revenue_2025: str
) -> Document:
    table = PositionedYearTable(
        page_number=12,
        scope="consolidated",
        years=("2025", "2024"),
        unit_context="($ in millions)",
        rows=(
            FinancialTableRow("Total net sales", {"2025": revenue_2025, "2024": revenue_2024}),
            FinancialTableRow("Gross margin", {"2025": "60", "2024": "50"}),
            FinancialTableRow("Total gross margin percentage", {"2025": "48.8%", "2024": "46.9%"}),
            FinancialTableRow("Operating income", {"2025": "30", "2024": "20"}),
            FinancialTableRow("Net income", {"2025": "15", "2024": "10"}),
            FinancialTableRow("Net income", {"2025": "1.5", "2024": "1.0"}, section="per_share"),
            FinancialTableRow("Total cost of sales", {"2025": "40", "2024": "35"}),
            FinancialTableRow("Total operating expenses", {"2025": "20", "2024": "19"}),
        ),
    )
    return Document(
        document_id=document_id,
        filename=filename,
        pages=[PageText(page_number=12, text="Financial statements", year_tables=(table,))],
        company_name=company,
        filing_type="10-K",
        fiscal_year="2025",
    )


def test_profitability_question_detection_is_narrow() -> None:
    assert is_profitability_question("How has profitability changed?")
    assert is_profitability_question("Compare profit margins")
    assert is_profitability_question("How did gross margin change?")
    assert is_profitability_question("Which operating expenses increased the most?")
    assert not is_profitability_question("What were net sales in 2025?")
    assert not is_profitability_question("Which operating expenses increased?")


def test_portfolio_demo_preserves_currency_scale_and_gross_profit() -> None:
    pdf = Path(__file__).resolve().parents[1] / "examples" / "northstar-annual-report.pdf"
    document = Document("northstar", pdf.name, extract_pdf_pages(pdf.read_bytes()))
    result = research_profitability([document])
    statement = result.reports[0].statement
    assert statement is not None
    trends = {trend.metric: trend for trend in statement.trends}
    assert trends["Revenue"].later_value == "USD 150 million"
    assert trends["Revenue"].change == "+USD 30 million (+25%)"
    assert trends["Gross margin"].later_value == "USD 60 million"


def test_workflow_extracts_trends_and_only_compares_matching_units() -> None:
    apple = _document("apple", "apple.pdf", "Apple", "100", "120")
    other = _document("other", "other.pdf", "Other", "80", "100")

    result = research_profitability([apple, other])

    assert result.found_evidence is True
    assert (
        "Revenue increased by $20 million from $100 million in fiscal 2024 to $120 million in fiscal 2025 (20%"
        in result.reports[0].answer
    )
    statement = result.reports[0].statement
    assert statement is not None
    assert any(trend.metric == "Net income" for trend in statement.trends)
    revenue = statement.trends[0]
    assert (revenue.earlier_year, revenue.later_year) == ("2024", "2025")
    assert (revenue.earlier_value, revenue.later_value) == ("$100 million", "$120 million")
    assert revenue.change == "+$20 million (+20%)"
    assert all(row.sentence in result.reports[0].answer for row in statement.trends)
    assert statement.trends[2].change == "+1.9 percentage points (+4.1%)"
    margin_change = statement.trends[2].calculation
    assert margin_change is not None
    assert margin_change.formula == "48.8 - 46.9"
    assert margin_change.result_value == "1.9"
    assert margin_change.result_unit == "percentage_points"
    assert [item.raw_value for item in margin_change.inputs] == ["46.9%", "48.8%"]
    relative_change = statement.trends[2].relative_calculation
    assert relative_change is not None
    assert relative_change.formula == "abs(48.8 - 46.9) / abs(46.9) * 100"
    assert relative_change.display_value == "4.1"
    assert relative_change.result_unit == "%"
    assert relative_change.rounding == (
        "Rounded to one decimal place with Decimal ROUND_HALF_EVEN."
    )
    assert [item.source.fact_id for item in margin_change.inputs] == [
        "apple:p12:t1:r3:2024:percentage",
        "apple:p12:t1:r3:2025:percentage",
    ]
    assert [item.source.page_number for item in margin_change.inputs] == [12, 12]
    assert [item.source.row_index for item in margin_change.inputs] == [3, 3]
    assert len(result.pairwise_differences) == 14
    assert {item.metric for item in result.pairwise_differences} == {
        "Revenue",
        "Gross margin",
        "Gross margin %",
        "Operating income",
        "Net income",
        "Cost of sales",
        "Operating expenses",
    }
    assert {item.fiscal_year for item in result.pairwise_differences} == {"2024", "2025"}
    assert "Gross margin % increased by 1.9 percentage points" in result.reports[0].answer
    assert "Cost of sales increased by $5 million" in result.reports[0].answer
    assert all(source.page_number == 12 for source in result.sources)


def test_statement_changes_handle_declines_and_zero_baselines() -> None:
    for old, new, expected in (
        ("100", "80", "−$20 million (−20%)"),
        ("0", "10", "+$10 million"),
        ("0", "0", "Unchanged"),
    ):
        result = research_profitability([_document("id", "report.pdf", "Firm", old, new)])
        statement = result.reports[0].statement
        assert statement is not None
        assert statement.trends[0].change == expected


def test_workflow_reports_missing_metrics_without_inventing_them() -> None:
    document = _document("one", "one.pdf", "One", "100", "120")
    table = document.pages[0].year_tables[0]
    table_without_income = PositionedYearTable(
        page_number=table.page_number,
        years=table.years,
        unit_context=table.unit_context,
        rows=(table.rows[0],),
    )
    document = document.__class__(
        document_id=document.document_id,
        filename=document.filename,
        pages=[
            PageText(
                page_number=12, text="Financial statements", year_tables=(table_without_income,)
            )
        ],
        company_name=document.company_name,
    )

    result = research_profitability([document])

    assert (
        "Missing statement evidence: Gross margin, Gross margin %, Operating income, Net income, Cost of sales, Operating expenses."
        in result.reports[0].answer
    )
    assert len(result.pairwise_differences) == 0


def test_missing_margin_period_is_explained_and_not_calculated() -> None:
    document = _document("one", "one.pdf", "One", "100", "120")
    table = document.pages[0].year_tables[0]
    rows = tuple(
        FinancialTableRow(row.label, {"2025": "48.8%"})
        if row.label == "Total gross margin percentage"
        else row
        for row in table.rows
    )
    incomplete_table = PositionedYearTable(
        page_number=table.page_number,
        years=table.years,
        unit_context=table.unit_context,
        rows=rows,
    )
    incomplete_document = Document(
        document_id=document.document_id,
        filename=document.filename,
        pages=[PageText(12, "Financial statements", (incomplete_table,))],
        company_name=document.company_name,
    )

    result = research_profitability([incomplete_document])

    statement = result.reports[0].statement
    assert statement is not None
    assert all(trend.metric != "Gross margin %" for trend in statement.trends)
    assert (
        "Gross margin % was 48.8% in fiscal 2025; no change was calculated because "
        "no fiscal 2024 value was extracted." in result.reports[0].answer
    )


def test_workflow_preserves_billion_scale() -> None:
    table = PositionedYearTable(
        page_number=12,
        years=("2025", "2024"),
        unit_context="($ in billions)",
        rows=(FinancialTableRow("Total revenue", {"2025": "$ 100", "2024": "$ 90"}),),
    )
    document = Document(
        document_id="billion-scale",
        filename="billion-scale.pdf",
        pages=[PageText(page_number=12, text="Financial statements", year_tables=(table,))],
    )

    result = research_profitability([document])

    assert "$10 billion" in result.reports[0].answer


def test_duplicate_table_rows_merge_when_one_omits_unit_or_currency_context() -> None:
    primary = PositionedYearTable(
        page_number=12,
        years=("2025", "2024"),
        unit_context="In millions, except shares in thousands",
        rows=(FinancialTableRow("Total net sales", {"2025": "120", "2024": "100"}),),
    )
    duplicate = PositionedYearTable(
        page_number=13,
        years=("2025", "2024"),
        unit_context=None,
        rows=(FinancialTableRow("Total net sales", {"2025": "$ 120", "2024": "$ 100"}),),
    )
    document = Document(
        document_id="duplicate",
        filename="duplicate.pdf",
        pages=[
            PageText(page_number=12, text="Revenue", year_tables=(primary,)),
            PageText(page_number=13, text="Revenue", year_tables=(duplicate,)),
        ],
    )

    result = research_profitability([document])

    assert result.conflicts == []
    assert "Revenue increased by $20 million" in result.reports[0].answer
    assert {source.page_number for source in result.reports[0].sources} == {12, 13}


def test_cost_increase_question_ranks_itemized_statement_lines() -> None:
    document = _document("cisco", "cisco.pdf", "Cisco", "100", "120")
    table = document.pages[0].year_tables[0]
    updated_table = PositionedYearTable(
        page_number=table.page_number,
        years=table.years,
        unit_context=table.unit_context,
        rows=(
            *table.rows,
            FinancialTableRow("Research and development", {"2025": "30", "2024": "15"}),
            FinancialTableRow("Sales and marketing", {"2025": "25", "2024": "20"}),
        ),
    )
    document = Document(
        document_id=document.document_id,
        filename=document.filename,
        pages=[PageText(12, "Income statement", (updated_table,))],
        company_name=document.company_name,
    )

    result = research_profitability([document], "Which operating expenses increased the most?")

    answer = result.reports[0].answer
    assert "Largest detailed cost increases, ranked by absolute amount" in answer
    assert "Research and development increased by $15 million" in answer
    assert answer.index("Research and development") < answer.index("Sales and marketing")
    assert any("Research and development" in source.excerpt for source in result.sources)


def test_cisco_report_extracts_reported_margin_percent_and_cost_line_increases(report_pdf) -> None:
    report_path = report_pdf("documents/independent_evaluation_2026-11-25/cisco-fy2025-10k.pdf")
    document = Document(
        document_id="cisco-real-report",
        filename=report_path.name,
        pages=extract_pdf_pages(report_path.read_bytes()),
        company_name="Cisco",
        filing_type="10-K",
        fiscal_year="2025",
    )

    result = research_profitability([document], "Which operating expenses increased the most?")

    answer = result.reports[0].answer
    assert "Gross margin % increased by 0.2 percentage points" in answer
    assert "Research and development increased by 1,317 million" in answer
    assert "Sales and marketing increased by 602 million" in answer
    assert 48 in {source.page_number for source in result.sources}
    assert 75 in {source.page_number for source in result.sources}


def test_independent_margin_and_driver_decisions() -> None:
    from app.schemas.answers import SourceExcerpt
    from app.services.claims import check_driver, verify_changes

    doc = _document("id", "example.pdf", "Example", "90", "100")
    review = research_profitability([doc]).reports[0].statement
    assert review
    verify_changes(doc, review)
    assert all(c.status == "supported" for c in review.claims)
    margin = review.claims[2]
    assert "1.9 percentage points" in margin.text and len(margin.fact_ids) == 2
    for text, expected in [
        ("Gross margin percentage increased in 2025 due to lower input costs.", "supported"),
        (
            "Gross margin percentage may have increased in 2025 due to lower input costs.",
            "unsupported",
        ),
        ("Gross margin percentage increased in 2024 due to lower input costs.", "unsupported"),
        ("Gross margin percentage decreased in 2025 due to lower input costs.", "unsupported"),
        (
            "The cause of the gross margin percentage change in 2025 was not disclosed.",
            "not_disclosed",
        ),
    ]:
        source = SourceExcerpt(page_number=2, excerpt=text, document_id="id")
        example = Document("id", "example.pdf", [PageText(2, text)])
        assert check_driver(text, example, review, [source]).status == expected
        assert (
            check_driver(
                text, example, review, [source.model_copy(update={"document_id": "other"})]
            ).status
            == "unsupported"
        )
    assert margin.status == "supported"


def test_profitability_keeps_margin_when_a_quoted_driver_is_hypothetical(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from app.schemas.answers import AnswerResponse, SourceExcerpt
    from app.services import research

    doc = _document("id", "example.pdf", "Example", "90", "100")
    text = "Gross margin percentage may have increased in 2025 due to lower input costs."
    doc.pages.append(PageText(13, "Item 7. Management's Discussion and Analysis. " + text))
    monkeypatch.setenv("AI_PROVIDER", "local")

    def draft(*args: object, **kwargs: object) -> AnswerResponse:
        return AnswerResponse(
            answer=text,
            found_evidence=True,
            sources=[SourceExcerpt(page_number=13, excerpt=text, document_id="id")],
        )

    monkeypatch.setattr(research, "answer_for_document", draft)
    answer = research.research_document(doc, "How has profitability changed and why?")
    assert answer.status == "partial"
    assert answer.statement and not answer.statement.explanation_verified
    assert answer.statement.claims[-1].status == "unsupported"
    assert "1.9 percentage points" in answer.answer
    assert text not in answer.answer
