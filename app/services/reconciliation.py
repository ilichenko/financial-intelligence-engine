"""Recompute accounting identities from cited cells in a single annual filing."""

import re
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel

from app.services.document_store import Document
from app.services.financial_table_parser import STATEMENT_TITLE_RE, PositionedYearTable
from app.services.pdf_reader import PageText


class InputCell(BaseModel):
    """A printed amount and its exact source within the selected document."""

    role: str
    label: str
    raw: str
    page: int
    table: int
    row: int
    unit: str | None


class Reconciliation(BaseModel):
    """Difference is the reported left side minus the calculated right side."""

    formula: str
    period: str
    inputs: list[InputCell]
    outcome: Literal["match", "within_rounding", "mismatch", "unavailable"] = "unavailable"
    reason: str = ""
    difference: Decimal | None = None
    tolerance: Decimal | None = None


LABELS = {
    "assets": {"total assets"},
    "liabilities": {"total liabilities"},
    "equity": {"total equity", "total stockholders equity", "total shareholders equity"},
    "gross profit": {"gross profit", "gross margin"},
    "revenue": {
        "revenue",
        "revenues",
        "net revenue",
        "net revenues",
        "total net revenue",
        "total net revenues",
        "net sales",
        "total net sales",
        "total revenue",
        "total revenues",
    },
    "cost": {
        "cost of sales",
        "cost of goods sold",
        "cost of revenue",
        "cost of revenues",
        "total cost of sales",
        "total cost of revenue",
        "total cost of revenues",
    },
    "net income": {"net income", "net loss", "net income (loss)", "net loss (income)"},
}
Source = tuple[PageText, int, PositionedYearTable]
RULES = (
    (
        "Assets = liabilities + equity",
        (("balance", "assets"), ("balance", "liabilities"), ("balance", "equity")),
        (1, -1, -1),
    ),
    (
        "Gross profit = revenue − cost of sales",
        (("income", "gross profit"), ("income", "revenue"), ("income", "cost")),
        (1, -1, 1),
    ),
    (
        "Net income on income statement = net income on cash flow statement",
        (("income", "net income"), ("cash", "net income")),
        (1, -1),
    ),
)


def _statement(page: PageText) -> str | None:
    titles = [
        line.strip().lower()
        for line in page.text.splitlines()
        if STATEMENT_TITLE_RE.fullmatch(line.strip())
    ]
    if len(titles) != 1 or len(page.year_tables) != 1:
        return None
    title = titles[0]
    if "consolidated" not in title or page.year_tables[0].scope != "consolidated":
        return None
    if "balance sheet" in title or "financial position" in title:
        return "balance"
    return "cash" if "cash flow" in title else "income"


def _amount(raw: str) -> Decimal | None:
    s = raw.strip()
    negative = s.startswith("(") and s.endswith(")")
    if negative:
        s = s[1:-1].strip()
    if not re.fullmatch(r"[$€£¥]?\s*-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", s):
        return None
    number = Decimal(s.lstrip("$€£¥ ").replace(",", ""))
    return -number if negative else number


def _annual_end(source: Source, year: str) -> str | None:
    header = source[0].text[:1000]
    month = (
        r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    )
    dates = re.findall(r"\byears? ended[:,]?\s+(" + month + r"\s+\d{1,2})\b", header, re.I)
    # A shared month/day heading applies to all annual columns. Multiple distinct
    # dates (e.g. a 52/53-week calendar) require explicit year-specific support.
    full = re.findall(r"(" + month + r"\s+\d{1,2}),?\s+(" + year + r")\b", header, re.I)
    if not dates:
        return None
    if full:
        matches = {d.casefold() for d, _ in full}
        return next(iter(matches)) if len(matches) == 1 else None
    days = set(re.findall(month + r"\s+\d{1,2}\b", header, re.I))
    return dates[0].casefold() if len(days) == 1 else None


def _check(
    year: str,
    formula: str,
    roles: tuple[tuple[str, str], ...],
    signs: tuple[int, ...],
    sources: dict[str, list[Source]],
) -> Reconciliation:
    result = Reconciliation(formula=formula, period=year, inputs=[])
    values = []
    issues = []
    units: set[str] = set()
    currencies = set()
    ends = set()
    for kind, role in roles:
        tables = [s for s in sources.get(kind, []) if year in s[2].years]
        if len(tables) != 1:
            issues.append(f"Expected one {kind} statement for {year} ({len(tables)} found).")
            continue
        page, index, table = tables[0]
        scale = set(
            re.findall(
                r"\b(thousand|million|billion)s?\b", (table.unit_context or "").split(",")[0], re.I
            )
        )
        if len(scale) != 1:
            issues.append("Printed monetary scale unavailable.")
        units.update(x.lower() for x in scale)
        symbols = set(
            re.findall(
                r"[$£€¥]|\b(?:USD|CAD|AUD|EUR|GBP|JPY)\b",
                (table.unit_context or "")
                + " "
                + " ".join(r.values_by_year.get(year, "") for r in table.rows),
            )
        )
        currencies.update(
            symbols - {"$"} if "$" in symbols and symbols & {"USD", "CAD", "AUD"} else symbols
        )
        if len(set(k for k, _ in roles)) > 1:
            ends.add(_annual_end(tables[0], year))
            if not symbols:
                issues.append("Currency evidence unavailable across statements.")
        matches = []
        for i, row in enumerate(table.rows, 1):
            if row.section == "per_share":
                continue
            label = " ".join(
                row.label.lower().replace("’", "").replace("'", "").strip(" :").split()
            )
            if label in LABELS[role] and year in row.values_by_year:
                raw = row.values_by_year[year]
                result.inputs.append(
                    InputCell(
                        role=role,
                        label=row.label,
                        raw=raw,
                        page=page.page_number,
                        table=index,
                        row=i,
                        unit=table.unit_context,
                    )
                )
                matches.append(_amount(raw))
        if len(matches) != 1 or matches[0] is None:
            issues.append(f"Missing, ambiguous or unreadable {role} on {kind} statement.")
        else:
            values.append(matches[0])
            if role == "cost" and matches[0] < 0:
                issues.append("Expense sign convention requires review.")
    if len(units) > 1 or len(currencies) > 1:
        issues.append("Incompatible units or currencies.")
    if None in ends or len(ends) > 1:
        issues.append("Matching annual period ends could not be established.")
    if issues:
        result.reason = " ".join(dict.fromkeys(issues))
        return result
    result.difference = sum((v * s for v, s in zip(values, signs)), Decimal(0))
    result.tolerance = sum(
        (Decimal(1).scaleb(int(v.as_tuple().exponent)) / 2 for v in values), Decimal(0)
    )
    result.outcome = (
        "match"
        if result.difference == 0
        else "within_rounding"
        if abs(result.difference) <= result.tolerance
        else "mismatch"
    )
    return result


def reconcile(document: Document) -> list[Reconciliation]:
    """Evaluate every recognized fiscal year using only this filing's statement tables."""
    sources: dict[str, list[Source]] = {}
    years: set[str] = set()
    for page in document.pages:
        kind = _statement(page)
        if kind:
            table = page.year_tables[0]
            years.update(table.years)
            sources.setdefault(kind, []).append((page, 1, table))
    return [
        _check(year, formula, roles, signs, sources)
        for year in sorted(years, reverse=True) or [document.fiscal_year or "unknown"]
        for formula, roles, signs in RULES
    ]
