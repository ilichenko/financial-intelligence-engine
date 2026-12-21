"""Conservative arithmetic for matching table answers across reports."""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Literal

from app.schemas.answers import (
    AnswerResponse,
    ComparableFinancialValue,
    ComparisonBlocker,
    ComparisonBlockReason,
    EvidenceConflict,
    FinancialFact,
    NumericDifference,
)
from app.services.document_store import Document
from app.services.metric_matching import (
    is_calendar_year_specific,
    is_quarter_specific,
    period_kind_for_metric,
)

_TO_MILLIONS: dict[Literal["thousand", "million", "billion"], Decimal] = {
    "thousand": Decimal("0.001"),
    "million": Decimal("1"),
    "billion": Decimal("1000"),
}

_BLOCKER_MESSAGES: dict[ComparisonBlockReason, str] = {
    "unsupported_period": "Automatic numeric comparison requires one fiscal year; quarterly and calendar-year requests are not compared.",
    "missing_evidence": "One or both reports did not provide accepted evidence for this question.",
    "unsupported_answer": "At least one answer did not come from deterministic financial-table extraction.",
    "source_attribution": "A figure could not be tied to a cited page in its selected report.",
    "missing_value": "One or both reports lack a cited figure for the requested fiscal year.",
    "unparseable_value": "A source figure could not be parsed as a comparable number with known units.",
    "ambiguous_value": "A report contains multiple inconsistent values for the same metric and year.",
    "metric_mismatch": "The reports yielded different financial metrics.",
    "currency_mismatch": "The figures use different currencies; no exchange-rate conversion was applied.",
    "unit_mismatch": "The figures use incompatible units or scales.",
    "value_type_mismatch": "One figure is an amount and the other is a percentage.",
    "period_mismatch": "The figures describe different period types, or one period type is unknown.",
    "scope_mismatch": "The figures have different or incomplete recorded scopes.",
    "conflicting_filings": "Filings for the same company contain conflicting figures for this period.",
}


@dataclass(frozen=True)
class ComparisonDecision:
    """A computed difference or the reason arithmetic was withheld."""

    difference: NumericDifference | None = None
    reason: ComparisonBlockReason | None = None

    def blocker(
        self,
        first_document_id: str,
        first_filename: str,
        second_document_id: str,
        second_filename: str,
    ) -> ComparisonBlocker | None:
        """Attach both report identities to a blocked comparison."""
        if self.reason is None:
            return None
        return ComparisonBlocker(
            document_ids=[first_document_id, second_document_id],
            filenames=[first_filename, second_filename],
            reason=self.reason,
            message=_BLOCKER_MESSAGES[self.reason],
        )


def _reported_scale(unit: str | None) -> Literal["thousand", "million", "billion"] | None:
    if unit == "thousand":
        return "thousand"
    if unit == "million":
        return "million"
    if unit == "billion":
        return "billion"
    return None


def _fact_from_structured(fact: FinancialFact) -> ComparableFinancialValue | None:
    raw = fact.raw_value.strip()
    if raw in {"—", "–"}:
        return None
    if fact.is_percentage:
        currency = None
        reported_scale = None
        value_type: Literal["amount", "percentage"] = "percentage"
    else:
        if fact.currency_symbol is None:
            # Do not compute a monetary difference unless both its currency symbol
            # and its printed magnitude are explicit in the source table.
            return None
        reported_scale = _reported_scale(fact.unit)
        if reported_scale is None:
            return None
        currency = fact.currency_symbol
        value_type = "amount"

    numeric = raw.removesuffix("%").strip()
    if currency and numeric.startswith(currency):
        numeric = numeric[len(currency) :].strip()
    negative = numeric.startswith("(") and numeric.endswith(")")
    if negative:
        numeric = numeric[1:-1]
    numeric = numeric.replace(",", "").replace(" ", "")
    try:
        value = Decimal(numeric)
    except InvalidOperation:
        return None
    if not value.is_finite():
        return None
    if negative:
        value = -value

    normalized_scale: Literal["thousand", "million", "billion"] | None
    if fact.is_percentage:
        normalized_value = value
        normalized_scale = None
    else:
        if reported_scale is None:
            return None
        normalized_value = value * _TO_MILLIONS[reported_scale]
        normalized_scale = "million"

    return ComparableFinancialValue(
        metric=fact.metric,
        period_label=fact.fiscal_year,
        value_type=value_type,
        raw_value=fact.raw_value,
        numeric_value=value,
        currency_symbol=currency,
        reported_scale=reported_scale,
        reported_unit_context=fact.unit_context,
        normalized_value=normalized_value,
        normalized_scale=normalized_scale,
        period_kind=fact.period_kind or period_kind_for_metric(fact.metric),
        scope=fact.scope.strip().casefold() if fact.scope else None,
    )


def _report_fact(
    answer: AnswerResponse, year: str, expected_document_id: str
) -> tuple[ComparableFinancialValue | None, ComparisonBlockReason | None]:
    if answer.method != "position-aware year-column table lookup":
        return None, "unsupported_answer"
    cited_pages = {source.page_number for source in answer.sources}
    if any(
        source.document_id and source.document_id != expected_document_id
        for source in answer.sources
    ):
        return None, "source_attribution"
    year_facts = [fact for fact in answer.financial_facts if fact.fiscal_year == year]
    if not year_facts:
        return None, "missing_value"
    if any(fact.page_number not in cited_pages for fact in year_facts):
        return None, "source_attribution"
    facts = [
        fact
        for structured_fact in year_facts
        if (fact := _fact_from_structured(structured_fact)) is not None
    ]
    if len(facts) != len(year_facts):
        return None, "unparseable_value"
    first = facts[0]
    first_signature = (
        first.metric,
        first.normalized_value,
        first.currency_symbol,
        first.normalized_scale,
        first.value_type,
        first.period_kind,
        first.scope,
    )
    if any(
        (
            fact.metric,
            fact.normalized_value,
            fact.currency_symbol,
            fact.normalized_scale,
            fact.value_type,
            fact.period_kind,
            fact.scope,
        )
        != first_signature
        for fact in facts[1:]
    ):
        return None, "ambiguous_value"
    return first, None


def compare_report_values(
    question: str,
    first_document_id: str,
    first_filename: str,
    first_answer: AnswerResponse,
    second_document_id: str,
    second_filename: str,
    second_answer: AnswerResponse,
) -> ComparisonDecision:
    """Compare report facts or return a reason the comparison was withheld."""
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    if len(years) != 1 or is_quarter_specific(question) or is_calendar_year_specific(question):
        return ComparisonDecision(reason="unsupported_period")
    if not first_answer.found_evidence or not second_answer.found_evidence:
        return ComparisonDecision(reason="missing_evidence")
    first, first_reason = _report_fact(first_answer, years[0], first_document_id)
    if first is None:
        return ComparisonDecision(reason=first_reason)
    second, second_reason = _report_fact(second_answer, years[0], second_document_id)
    if second is None:
        return ComparisonDecision(reason=second_reason)
    if first.metric != second.metric:
        return ComparisonDecision(reason="metric_mismatch")
    if first.value_type != second.value_type:
        return ComparisonDecision(reason="value_type_mismatch")
    if first.currency_symbol != second.currency_symbol:
        return ComparisonDecision(reason="currency_mismatch")
    if first.normalized_scale != second.normalized_scale:
        return ComparisonDecision(reason="unit_mismatch")
    if not first.period_kind or first.period_kind != second.period_kind:
        return ComparisonDecision(reason="period_mismatch")
    if not first.scope or first.scope != second.scope:
        return ComparisonDecision(reason="scope_mismatch")
    if first.normalized_value is None or second.normalized_value is None:
        return ComparisonDecision(reason="unparseable_value")

    difference = first.normalized_value - second.normalized_value
    if difference > 0:
        direction = "first_higher"
        higher_document_id = first_document_id
        higher_filename = first_filename
    elif difference < 0:
        direction = "second_higher"
        higher_document_id = second_document_id
        higher_filename = second_filename
    else:
        direction = "equal"
        higher_document_id = None
        higher_filename = None

    return ComparisonDecision(
        difference=NumericDifference(
            metric=first.metric,
            fiscal_year=years[0],
            difference_value=format(abs(difference).normalize(), "f"),
            unit="percentage_points" if first.value_type == "percentage" else "million",
            currency_symbol=first.currency_symbol,
            direction=direction,
            higher_document_id=higher_document_id,
            higher_filename=higher_filename,
        )
    )


def format_difference_summary(difference: NumericDifference) -> str:
    """Render structured comparison values as a short human-readable sentence."""
    amount = format(Decimal(difference.difference_value), ",f")
    if difference.unit == "percentage_points":
        rendered = f"{amount} percentage points"
    else:
        rendered = f"{difference.currency_symbol}{amount} {difference.unit}"
    if difference.direction == "equal":
        return f"Difference: {rendered}. Both reports show the same value."
    return (
        f"Difference: {difference.higher_filename} is higher by {rendered} "
        f"in fiscal {difference.fiscal_year}."
    )


def find_same_company_conflicts(
    per_report_answers: list[tuple[Document, AnswerResponse]],
) -> list[EvidenceConflict]:
    """Flag different deterministic values across filings for one issuer and period."""
    grouped: dict[tuple[str, str, str, str | None], list[tuple[Document, FinancialFact]]] = {}
    for document, answer in per_report_answers:
        if not document.company_name:
            continue
        company = re.sub(
            r"\b(incorporated|inc|corporation|corp|company|co|limited|ltd|plc)\b\.?",
            "",
            document.company_name.casefold(),
        )
        company = " ".join(company.replace(",", " ").split())
        for fact in answer.financial_facts:
            if not fact.scope:
                continue
            scope = fact.scope.strip().casefold() if fact.scope else None
            key = (company, fact.metric.casefold(), fact.fiscal_year, scope)
            grouped.setdefault(key, []).append((document, fact))

    conflicts = []
    for (_, metric, year, _scope), entries in grouped.items():
        compatible_entries: dict[
            tuple[str | None, str | None, bool, str | None],
            list[tuple[Document, FinancialFact]],
        ] = {}
        for document, fact in entries:
            unit = _normalized_unit(fact)
            compatible_entries.setdefault(
                (
                    fact.currency_symbol,
                    unit,
                    fact.is_percentage,
                    fact.period_kind or period_kind_for_metric(fact.metric),
                ),
                [],
            ).append((document, fact))

        for (
            _currency,
            normalized_unit,
            _is_percentage,
            _period_kind,
        ), group in compatible_entries.items():
            if len({_normalized_fact_value(fact) for _, fact in group}) <= 1:
                continue
            first_document = group[0][0]
            reported_units = {fact.unit for _, fact in group}
            values = [fact.raw_value for _, fact in group]
            unit = normalized_unit
            if len(reported_units) > 1:
                values = [f"{fact.raw_value} {fact.unit}".strip() for _, fact in group]
                unit = None
            conflicts.append(
                EvidenceConflict(
                    company_name=first_document.company_name or "",
                    metric=metric,
                    fiscal_year=year,
                    document_ids=[document.document_id for document, _ in group],
                    filenames=[document.filename for document, _ in group],
                    values=values,
                    unit=unit,
                )
            )
    return conflicts


def _normalized_unit(fact: FinancialFact) -> str | None:
    if fact.is_percentage:
        return "percentage_points"
    scale = _reported_scale(fact.unit)
    if fact.currency_symbol is not None and scale is not None:
        return "million"
    return fact.unit


def _normalized_fact_value(fact: FinancialFact) -> Decimal | str:
    raw = fact.raw_value.strip().removesuffix("%").replace(",", "").replace(" ", "")
    if fact.currency_symbol and raw.startswith(fact.currency_symbol):
        raw = raw[len(fact.currency_symbol) :]
    negative = raw.startswith("(") and raw.endswith(")")
    if negative:
        raw = raw[1:-1]
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return raw
    value = -value if negative else value
    scale = _reported_scale(fact.unit)
    if not fact.is_percentage and fact.currency_symbol is not None and scale is not None:
        return value * _TO_MILLIONS[scale]
    return value
