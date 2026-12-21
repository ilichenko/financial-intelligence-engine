"""Accounting identities must retain their operands and explain withheld arithmetic."""

from decimal import Decimal

import pytest

from app.services.document_store import Document
from app.services.financial_table_parser import FinancialTableRow, PositionedYearTable
from app.services.pdf_reader import PageText
from app.services.reconciliation import reconcile


def statement(
    number: int, title: str, rows: list[tuple[str, str]], day: str = "December 31"
) -> PageText:
    table = PositionedYearTable(
        number,
        ("2025",),
        tuple(FinancialTableRow(label, {"2025": value}) for label, value in rows),
        "USD in millions",
        scope="consolidated",
    )
    return PageText(number, f"Consolidated {title}\nYear ended {day}, 2025", (table,))


@pytest.mark.parametrize(
    ("assets", "outcome", "gap"),
    [
        ("100", "match", 0),
        ("101", "within_rounding", 1),
        ("103", "mismatch", 3),
        ("—", "unavailable", None),
    ],
)
def test_balance_outcomes(assets: str, outcome: str, gap: int | None) -> None:
    page = statement(
        4,
        "Balance Sheets",
        [("Total assets", assets), ("Total liabilities", "60"), ("Total equity", "40")],
    )
    result = reconcile(Document("id", "example.pdf", [page]))[0]
    assert (result.outcome, result.difference) == (outcome, gap)
    assert result.tolerance == (None if gap is None else Decimal("1.5"))
    assert [c.page for c in result.inputs] == [4, 4, 4]
    assert result.inputs[0].raw == assets


def test_income_identities_require_distinct_statements_and_matching_periods() -> None:
    income = statement(
        3,
        "Statements of Income",
        [("Revenue", "100"), ("Cost of sales", "70"), ("Gross profit", "30"), ("Net loss", "(2)")],
    )
    cash = [("Net loss", "(2)")]

    def checks(pages: list[PageText]) -> list[str]:
        return [r.outcome for r in reconcile(Document("id", "example.pdf", pages))]

    assert checks([income, statement(5, "Statements of Cash Flows", cash)]) == [
        "unavailable",
        "match",
        "match",
    ]
    assert (
        checks([income, statement(5, "Statements of Cash Flows", cash, "March 31")])[-1]
        == "unavailable"
    )
    assert checks([income])[-1] == "unavailable"
