from pathlib import Path

from pypdf import PdfReader

from app.services.financial_table_parser import (
    FinancialTableRow,
    PositionedText,
    PositionedYearTable,
    infer_statement_period_kind,
    merge_statement_text_table,
    parse_positioned_year_table,
    parse_statement_text_table,
)
from app.services.pdf_reader import extract_pdf_pages


def test_statement_titles_distinguish_flows_from_balances() -> None:
    assert infer_statement_period_kind("Consolidated Statements of Operations") == "flow"
    assert infer_statement_period_kind("Consolidated Balance Sheets") == "point_in_time"
    assert infer_statement_period_kind("Financial statements") is None


def test_reading_order_fallback_extracts_statement_rows_with_units_and_periods() -> None:
    text = """ACME INC.
CONSOLIDATED STATEMENTS OF OPERATIONS
(in millions, except per share data)
Year Ended December 31,
2025 2024 2023
Total revenue $ 100 $ 90 $ 80
Net income $ 20 $ 18 $ 15
See accompanying notes to consolidated financial statements."""

    table = parse_statement_text_table(7, text)

    assert table is not None
    assert table.page_number == 7
    assert table.years == ("2025", "2024", "2023")
    assert table.unit_context == "(in millions, except per share data)"
    assert table.get_row("Total revenue").values_by_year["2025"] == "$ 100"
    assert table.get_row("Net income").values_by_year["2024"] == "$ 18"


def test_reading_order_fallback_extracts_common_share_eps_from_earnings_statement() -> None:
    text = """LOWE'S COMPANIES, INC.
CONSOLIDATED STATEMENTS OF EARNINGS
(In millions, except per share data)
Fiscal Years Ended
January 30, 2026 January 31, 2025 February 2, 2024
Net earnings $ 6,654 $ 6,957 $ 7,726
Basic earnings per common share $ 12.02 $ 12.25 $ 13.23
Diluted earnings per common share $ 11.85 $ 12.23 $ 13.20"""

    table = parse_statement_text_table(50, text)

    assert table is not None
    diluted = table.get_row("Diluted earnings per common share")
    assert diluted is not None
    assert diluted.section == "per_share"
    assert diluted.values_by_year["2025"] == "$ 12.23"


def test_reading_order_fallback_recognizes_billions_scale() -> None:
    text = """ACME INC.
CONSOLIDATED STATEMENTS OF OPERATIONS
(in billions)
Year Ended December 31,
2025 2024
Total revenue $ 100 $ 90
Net income $ 20 $ 18"""

    table = parse_statement_text_table(7, text)

    assert table is not None
    assert table.unit_context == "(in billions)"
    assert table.get_row("Total revenue").values_by_year == {"2025": "$ 100", "2024": "$ 90"}


def test_reading_order_fallback_marks_rows_in_earnings_per_share_sections() -> None:
    text = """QUALCOMM INC.
CONSOLIDATED STATEMENTS OF OPERATIONS
(In millions, except per share data)
Year Ended
2025 2024
Net income $ 5,541 $ 10,142
Basic earnings (loss) per share:
Continuing operations $ 5.05 $ 9.06
Net income $ 5.05 $ 9.09
Diluted earnings (loss) per share:
Continuing operations $ 5.01 $ 8.94
Net income $ 5.01 $ 8.97"""

    table = parse_statement_text_table(59, text)

    assert table is not None
    net_income_rows = [row for row in table.rows if row.label == "Net income"]
    assert net_income_rows[0].section is None
    assert net_income_rows[1].section == "per_share"
    assert net_income_rows[2].section == "per_share"
    assert net_income_rows[2].values_by_year["2025"] == "$ 5.01"


def test_reading_order_fallback_handles_years_on_separate_lines() -> None:
    text = """ACME INC.
Consolidated Statements of Operations
Year Ended
December 31,
2025
December 31,
2024
(In millions)
Net income $ 100 $ 80"""

    table = parse_statement_text_table(12, text)

    assert table is not None
    assert table.years == ("2025", "2024")
    assert table.unit_context == "(In millions)"
    assert table.get_row("Net income").values_by_year == {
        "2025": "$ 100",
        "2024": "$ 80",
    }


def test_amd_fy2025_income_statement_row_is_recovered() -> None:
    project_root = Path(__file__).resolve().parents[1]
    pdf_path = project_root / "documents/development/2026-11-24/amd-fy2025-10k.pdf"
    page_text = PdfReader(pdf_path).pages[60].extract_text()

    table = parse_statement_text_table(61, page_text)

    assert table is not None
    assert table.years == ("2025", "2024", "2023")
    assert table.unit_context == "(In millions, except per share amounts)"
    assert table.get_row("Net income").values_by_year["2025"] == "$ 4,335"


def test_ibm_fy2025_income_statement_without_preceding_heading_is_recovered() -> None:
    project_root = Path(__file__).resolve().parents[1]
    pdf_path = project_root / "documents/development/2026-11-24/ibm-fy2025-annual-report.pdf"
    page_text = PdfReader(pdf_path).pages[43].extract_text()

    table = parse_statement_text_table(44, page_text)

    assert table is not None
    assert table.years == ("2025", "2024", "2023")
    assert table.unit_context == "($ in millions except per share amounts)"
    assert table.get_row("Net income").values_by_year["2025"] == "$ 10,593"


def test_oracle_fy2026_table_keeps_unit_context_from_statement_header() -> None:
    project_root = Path(__file__).resolve().parents[1]
    pdf_path = project_root / "documents/development/2026-11-24/oracle-fy2026-10k.pdf"
    page_text = PdfReader(pdf_path).pages[66].extract_text()

    table = parse_statement_text_table(67, page_text)

    assert table is not None
    assert table.unit_context == "(in millions, except per share data)"
    assert table.get_row("Net income").values_by_year["2025"] == "$ 12,443"


def test_statement_fallback_fills_missing_unit_context_on_positioned_table() -> None:
    positioned = PositionedYearTable(
        page_number=9,
        years=("2025", "2024"),
        rows=(FinancialTableRow("Net income", {"2025": "$ 100", "2024": "$ 90"}),),
    )
    fallback = PositionedYearTable(
        page_number=9,
        years=("2025", "2024"),
        rows=(FinancialTableRow("Net income", {"2025": "$ 100", "2024": "$ 90"}),),
        unit_context="(in millions)",
    )

    merged = merge_statement_text_table((positioned,), fallback)

    assert len(merged) == 1
    assert merged[0].unit_context == "(in millions)"


def test_parse_positioned_year_columns_and_row_values() -> None:
    fragments = [
        PositionedText(x=300, y=100, text="2025"),
        PositionedText(x=400, y=100, text="2024"),
        PositionedText(x=40, y=80, text="Net Sales"),
        PositionedText(x=300, y=80, text="$ 10,000"),
        PositionedText(x=400, y=80, text="$ 9,500"),
        PositionedText(x=40, y=60, text="Operating income"),
        PositionedText(x=280, y=60, text="(250)"),
        PositionedText(x=380, y=60, text="300"),
    ]

    table = parse_positioned_year_table(6, fragments)

    assert table is not None
    assert table.page_number == 6
    assert table.years == ("2025", "2024")
    assert table.get_row("net sales").values_by_year == {
        "2025": "$ 10,000",
        "2024": "$ 9,500",
    }
    assert table.get_row("Operating income").values_by_year == {
        "2025": "(250)",
        "2024": "300",
    }


def test_positioned_parser_drops_prose_fragments_but_keeps_financial_rows() -> None:
    fragments = [
        PositionedText(x=300, y=100, text="2025"),
        PositionedText(x=400, y=100, text="2024"),
        PositionedText(x=40, y=80, text="Net sales"),
        PositionedText(x=280, y=80, text="$ 10,000"),
        PositionedText(x=380, y=80, text="$ 9,500"),
        PositionedText(x=40, y=60, text="In fiscal expenses by approximately"),
        PositionedText(x=300, y=60, text="$ 800"),
        PositionedText(x=400, y=60, text="$ 700"),
        PositionedText(x=40, y=40, text="Cost of revenue"),
        PositionedText(x=300, y=40, text="4,000"),
        PositionedText(x=400, y=40, text="3,700"),
    ]

    table = parse_positioned_year_table(12, fragments)

    assert table is not None
    assert [row.label for row in table.rows] == ["Net sales", "Cost of revenue"]


def test_skip_incomplete_rows_instead_of_guessing_missing_cells() -> None:
    fragments = [
        PositionedText(x=300, y=100, text="2025"),
        PositionedText(x=400, y=100, text="2024"),
        PositionedText(x=40, y=80, text="Net Sales"),
        PositionedText(x=280, y=80, text="$ 10,000"),
    ]

    table = parse_positioned_year_table(6, fragments)

    assert table is None


def test_parse_target_annual_summary_using_pypdf_positions() -> None:
    project_root = Path(__file__).resolve().parents[1]
    pdf_path = project_root / "documents/validation/target-fy2025-annual-report.pdf"
    pages = extract_pdf_pages(pdf_path.read_bytes())
    table = pages[5].year_table

    assert table is not None
    assert table.years == ("2025", "2024", "2023", "2022", "2021")
    assert table.unit_context == "(in millions)"
    assert table.get_row("Net Sales").values_by_year["2025"] == "$ 104,780"
    assert table.get_row("Net Sales").values_by_year["2024"] == "$ 106,566"
    assert table.get_row("T otal assets").values_by_year["2025"] == "$ 59,490"
    assert (
        table.get_row(
            "Long-term debt and other borrowings, including current portion"
        ).values_by_year["2025"]
        == "$ 16,456"
    )
    assert table.get_row("Operating cash flow (in millions)").values_by_year["2025"] == "$ 6,562"
    assert table.get_row("Total number of stores").values_by_year["2025"] == "1,995"
    assert table.get_row("Comparable sales change (c)").values_by_year["2025"] == "(2.6) %"


def test_parse_starbucks_inline_rows_with_change_column() -> None:
    project_root = Path(__file__).resolve().parents[1]
    pdf_path = project_root / "documents/validation/starbucks-fy2025-annual-report.pdf"
    pages = extract_pdf_pages(pdf_path.read_bytes())
    table = pages[33].year_table

    assert table is not None
    assert table.years == ("2025", "2024")
    assert len(table.rows) == 4
    assert table.get_row("Total net revenues").values_by_year == {
        "2025": "$ 37,184.4",
        "2024": "$ 36,176.2",
    }


def test_parse_lowes_full_date_headers_and_amount_columns() -> None:
    project_root = Path(__file__).resolve().parents[1]
    pdf_path = project_root / "documents/validation/lowes-fy2025-annual-report.pdf"
    pages = extract_pdf_pages(pdf_path.read_bytes())
    table = pages[49].year_table

    assert table is not None
    assert table.years == ("2026", "2025", "2024")
    assert table.get_row("Net sales").values_by_year == {
        "2026": "$ 86,286",
        "2025": "$ 83,674",
        "2024": "$ 86,377",
    }
    assert table.get_row("Operating income").values_by_year == {
        "2026": "10,153",
        "2025": "10,466",
        "2024": "11,557",
    }
    assert table.get_row("Gross margin").percentages_by_year == {
        "2026": "33.48%",
        "2025": "33.32%",
        "2024": "33.39%",
    }


def test_parse_lowes_cash_flow_dashes_and_rows_after_them() -> None:
    project_root = Path(__file__).resolve().parents[1]
    pdf_path = project_root / "documents/validation/lowes-fy2025-annual-report.pdf"
    pages = extract_pdf_pages(pdf_path.read_bytes())
    table = pages[52].year_table

    assert table is not None
    assert len(table.rows) == 31
    assert table.get_row("Gain on sale of business").values_by_year == {
        "2026": "—",
        "2025": "(177)",
        "2024": "(79)",
    }
    assert table.get_row("Cash and cash equivalents, end of year").values_by_year == {
        "2026": "$ 982",
        "2025": "$ 1,761",
        "2024": "$ 921",
    }


def test_parse_multiple_lowes_statements_on_one_page() -> None:
    project_root = Path(__file__).resolve().parents[1]
    pdf_path = project_root / "documents/validation/lowes-fy2025-annual-report.pdf"
    pages = extract_pdf_pages(pdf_path.read_bytes())
    tables = pages[49].year_tables

    assert len(tables) == 3
    assert tables[0].get_row("Net sales").values_by_year["2025"] == "$ 83,674"
    assert tables[1].unit_context == "(In millions, except percentage data)"
    assert tables[1].get_row("Comprehensive income").values_by_year == {
        "2026": "$ 6,637",
        "2025": "$ 6,945",
        "2024": "$ 7,719",
    }
    eps = tables[2].get_row("Diluted earnings per common share")
    assert eps is not None
    assert eps.section == "per_share"
    assert eps.values_by_year["2025"] == "$ 12.23"
    translation_adjustments = tables[1].get_row(
        "Foreign currency translation adjustments – net of tax"
    )
    assert translation_adjustments.values_by_year == {
        "2026": "—",
        "2025": "—",
        "2024": "5",
    }
    assert translation_adjustments.percentages_by_year == {
        "2026": "—",
        "2025": "—",
        "2024": "0.01%",
    }


def test_fallback_extracts_statements_across_more_issuers_and_layouts() -> None:
    project_root = Path(__file__).resolve().parents[1]
    cases = (
        (
            "independent_evaluation_2026-11-25/cisco-fy2025-10k.pdf",
            75,
            "Total revenue",
            "2025",
            "56,654",
        ),
        (
            "independent_evaluation_2026-11-25/nvidia-fy2025-10k.pdf",
            146,
            "Total current assets",
            "2025",
            "80,126",
        ),
        (
            "independent_evaluation_2026-11-25/qualcomm-fy2025-10k.pdf",
            61,
            "Net income from continuing operations",
            "2025",
            "$ 5,541",
        ),
    )
    for relative_path, page_number, label, year, expected in cases:
        pdf_path = project_root / "documents" / relative_path
        page_text = PdfReader(pdf_path).pages[page_number - 1].extract_text()
        table = parse_statement_text_table(page_number, page_text)
        assert table is not None, relative_path
        assert table.get_row(label).values_by_year[year] == expected, relative_path


def test_auditor_opinion_is_not_mistaken_for_a_financial_statement_table() -> None:
    project_root = Path(__file__).resolve().parents[1]
    pdf_path = project_root / "documents/independent_evaluation_2026-11-25/cisco-fy2025-10k.pdf"
    page_text = PdfReader(pdf_path).pages[70].extract_text()

    assert parse_statement_text_table(71, page_text) is None
