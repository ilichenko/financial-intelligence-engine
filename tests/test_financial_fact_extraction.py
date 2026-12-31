from app.services.document_store import Document
from app.services.financial_fact_extraction import extract_structured_financial_facts
from app.services.financial_table_parser import FinancialTableRow, PositionedYearTable
from app.services.metric_matching import period_kind_for_metric
from app.services.pdf_reader import PageText


def test_facts_keep_raw_labels_values_and_source_provenance():
    table = PositionedYearTable(
        page_number=12,
        years=("2025", "2024"),
        unit_context="(in millions)",
        period_kind="flow",
        rows=(
            FinancialTableRow(
                "Total net sales",
                {"2025": "$ 416,161", "2024": "$ 391,035"},
                {"2025": "15%", "2024": "2%"},
            ),
            FinancialTableRow("Regional revenue", {"2025": "$ 10"}),
            FinancialTableRow("Net income", {"2025": "$ 5.05"}, section="per_share"),
        ),
    )
    document = Document(
        document_id="report-1",
        filename="annual-report.pdf",
        pages=[PageText(page_number=12, text="", year_tables=(table,))],
    )

    facts = extract_structured_financial_facts(document)

    assert [fact.metric for fact in facts] == ["net revenue"] * 4
    assert facts[0].reported_label == "Total net sales"
    assert facts[0].period_label == "2025"
    assert facts[0].raw_value == "$ 416,161"
    assert facts[0].value_type == "amount"
    assert facts[0].page_number == 12
    assert facts[0].table_index == facts[0].row_index == 1
    assert facts[0].unit_context == "(in millions)"
    assert facts[0].period_kind == "flow"
    assert facts[1].raw_value == "15%"
    assert facts[1].value_type == "percentage"
    assert {fact.period_label for fact in facts} == {"2025", "2024"}


def test_period_kind_mapping_covers_supported_metric_types_only() -> None:
    assert period_kind_for_metric("Total net sales") == "flow"
    assert period_kind_for_metric("Total assets") == "point_in_time"
    assert period_kind_for_metric("Unclassified operating detail") is None
