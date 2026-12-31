"""A deterministic, three-step profitability review over parsed statements."""

from __future__ import annotations

import re
from decimal import ROUND_HALF_EVEN, Decimal, InvalidOperation
from typing import Literal, TypedDict

from app.schemas.answers import (
    CalculationProvenance,
    EvidenceConflict,
    FinancialSourceReference,
    NumericDifference,
    ReportedFinancialValue,
    ResearchReportAnswer,
    ResearchResponse,
    SourceExcerpt,
    StatementReview,
    StatementTrend,
)
from app.services.document_store import Document
from app.services.financial_table_parser import parse_reported_gross_margin_percentage
from app.services.metric_matching import canonical_metric

_METRICS = (
    "Revenue",
    "Gross margin",
    "Gross margin %",
    "Operating income",
    "Net income",
    "Cost of sales",
    "Operating expenses",
)
_OPERATING_INCOME_LABELS = {
    "income from operations",
    "operating income",
    "operating profit",
}
_GROSS_MARGIN_LABELS = {"gross margin", "total gross margin"}
_GROSS_MARGIN_PERCENT_LABELS = {
    "gross margin percentage",
    "total gross margin percentage",
}
_COST_LABELS = {"cost of sales", "total cost of sales"}
_OPERATING_EXPENSE_LABELS = {"operating expenses", "total operating expenses"}
_CURRENCY_RE = re.compile(r"[$€£¥]|\b(?:USD|CAD|AUD|EUR|GBP|JPY)\b", re.IGNORECASE)
_SCALE_RE = re.compile(
    r"^\s*[([]?\s*(?:(?:[$€£¥]|USD|CAD|AUD|EUR|GBP|JPY)\s*)?(?:in\s+)?(millions?|thousands?|billions?)\b",
    re.IGNORECASE,
)
_PROFITABILITY_RE = re.compile(
    r"\bprofitab(?:ility|le)\b|\bprofit\s+margins?\b|\bgross\s+margins?\b",
    re.IGNORECASE,
)
_COST_INCREASE_RE = re.compile(
    r"\b(?:which|what)\b.{0,45}\b(?:costs?|expenses?)\b.{0,45}"
    r"\b(?:increased?|rose|grew|went\s+up)\b.{0,25}\b(?:the\s+)?"
    r"(?:most|largest|biggest|fastest|strongest)\b"
    r"|\b(?:largest|biggest|highest|most|fastest|strongest)\b.{0,35}"
    r"\b(?:costs?|expenses?)\b.{0,35}\b(?:increase|rise|growth|change)\b"
    r"|\b(?:costs?|expenses?)\b.{0,45}\b(?:increased?|rose|grew)\s+(?:the\s+)?most\b",
    re.IGNORECASE,
)


class _ReportValue(TypedDict):
    scope: str | None
    value: Decimal
    raw: str
    currency: str | None
    scale: str | None
    source: SourceExcerpt
    year: str
    financial_source: FinancialSourceReference


_COST_COMPONENT_RE = re.compile(
    r"\b(?:costs?|expenses?)\b|\bresearch\s+and\s+development\b|"
    r"\bsales\s+and\s+marketing\b|\bgeneral\s+and\s+administrative\b|"
    r"\bamortization\b|\bdepreciation\b|\brestructuring\b",
    re.IGNORECASE,
)


def is_profitability_question(question: str) -> bool:
    """Route explicit profitability requests through the staged workflow."""
    return bool(_PROFITABILITY_RE.search(question) or _COST_INCREASE_RE.search(question))


def is_cost_increase_question(question: str) -> bool:
    """Recognize questions asking which reported expense lines rose most."""
    return bool(_COST_INCREASE_RE.search(question))


def _metric_for_label(label: str) -> str | None:
    normalized = " ".join(re.findall(r"[a-z0-9]+", label.casefold()))
    metric = canonical_metric(label)
    if metric in {"revenue", "net revenue"}:
        return "Revenue"
    if metric == "net income":
        return "Net income"
    if metric == "gross profit" or normalized in _GROSS_MARGIN_LABELS:
        return "Gross margin"
    if normalized in _GROSS_MARGIN_PERCENT_LABELS:
        return "Gross margin %"
    if normalized in _COST_LABELS:
        return "Cost of sales"
    if normalized in _OPERATING_EXPENSE_LABELS:
        return "Operating expenses"
    if normalized in _OPERATING_INCOME_LABELS:
        return "Operating income"
    return None


def _decimal_value(raw_value: str) -> Decimal | None:
    value = raw_value.strip()
    if value in {"—", "–", "-"}:
        return None
    negative = value.startswith("(") and value.endswith(")")
    if negative:
        value = value[1:-1]
    value = _CURRENCY_RE.sub("", value).replace(",", "").replace("%", "").strip()
    try:
        result = Decimal(value)
    except InvalidOperation:
        return None
    return -result if negative else result


def _format_decimal(value: Decimal) -> str:
    return format(value.normalize(), "f")


def _format_display_decimal(value: Decimal) -> str:
    return format(value.normalize(), ",f")


def _unit_info(
    metric: str, raw_value: str, unit_context: str | None
) -> tuple[str | None, str | None]:
    if metric == "Gross margin %":
        return None, "percentage_points"
    context = unit_context or ""
    scale_match = _SCALE_RE.search(context)
    scale = scale_match.group(1).casefold().rstrip("s") if scale_match else None
    currency_match = _CURRENCY_RE.search(raw_value) or _CURRENCY_RE.search(context)
    return (currency_match.group(0).upper() if currency_match else None, scale)


def _value_text(raw_value: str, currency: str | None, scale: str | None) -> str:
    value = raw_value.strip()
    if scale == "percentage_points":
        return value if "%" in value else f"{value} percentage points"
    if currency and not _CURRENCY_RE.search(value):
        value = f"{currency}{' ' if currency.isalpha() else ''}{value}"
    if scale:
        value = f"{value} {scale}"
    return value


def _financial_source_reference(
    document: Document,
    page_number: int,
    table_index: int,
    row_index: int,
    period_label: str,
    value_type: Literal["amount", "percentage"],
) -> FinancialSourceReference:
    fact_id = (
        f"{document.document_id}:p{page_number}:t{table_index}:r{row_index}:"
        f"{period_label}:{value_type}"
    )
    return FinancialSourceReference(
        fact_id=fact_id,
        document_id=document.document_id,
        filename=document.filename,
        page_number=page_number,
        table_index=table_index,
        row_index=row_index,
        period_label=period_label,
        value_type=value_type,
    )


def _reported_unit(metric: str, value: _ReportValue) -> str:
    if metric == "Gross margin %":
        return "%"
    return (
        " ".join(part for part in (value["currency"], value["scale"]) if part) or "reported units"
    )


def _reported_input(metric: str, value: _ReportValue) -> ReportedFinancialValue:
    return ReportedFinancialValue(
        metric=metric,
        raw_value=value["raw"],
        unit=_reported_unit(metric, value),
        source=value["financial_source"],
    )


def _collect_report_values(
    document: Document,
) -> dict[tuple[str, str], list[_ReportValue]]:
    values: dict[tuple[str, str], list[_ReportValue]] = {}
    for page in document.pages:
        tables = list(page.year_tables)
        percentage_table = parse_reported_gross_margin_percentage(page.page_number, page.text)
        if percentage_table and not any(
            table.page_number == percentage_table.page_number
            and any(row.label.casefold() == "gross margin percentage" for row in table.rows)
            for table in tables
        ):
            tables.append(percentage_table)
        for table_index, table in enumerate(tables, start=1):
            for row_index, row in enumerate(table.rows, start=1):
                if row.section == "per_share":
                    continue
                metric = _metric_for_label(row.label)
                if metric is None:
                    continue
                for year, raw_value in row.values_by_year.items():
                    parsed = _decimal_value(raw_value)
                    if parsed is None:
                        continue
                    currency, scale = _unit_info(metric, raw_value, table.unit_context)
                    value_type: Literal["amount", "percentage"] = (
                        "percentage" if metric == "Gross margin %" else "amount"
                    )
                    source = SourceExcerpt(
                        page_number=table.page_number,
                        filename=document.filename,
                        document_id=document.document_id,
                        excerpt=(
                            f"Parsed statement row (table {table_index}, row {row_index}): "
                            f"{row.label}; fiscal {year}: {raw_value}; "
                            f"unit context: {table.unit_context or 'not stated on this page'}"
                        ),
                    )
                    values.setdefault((metric, year), []).append(
                        {
                            "value": parsed,
                            "scope": table.scope,
                            "raw": raw_value,
                            "currency": currency,
                            "scale": scale,
                            "source": source,
                            "year": year,
                            "financial_source": _financial_source_reference(
                                document,
                                table.page_number,
                                table_index,
                                row_index,
                                year,
                                value_type,
                            ),
                        }
                    )
    return values


def _cost_component_increases(
    document: Document, years: list[str]
) -> list[tuple[Decimal, str, str, list[SourceExcerpt]]]:
    """Rank rising detailed expense rows from income statement tables."""
    if len(years) != 2:
        return []
    candidates: dict[tuple[str, str], list[_ReportValue]] = {}
    for page in document.pages:
        for table_index, table in enumerate(page.year_tables, start=1):
            metrics = [_metric_for_label(row.label) for row in table.rows]
            if "Revenue" not in metrics or "Operating income" not in metrics:
                continue
            for row_index, row in enumerate(table.rows, start=1):
                if row.section == "per_share":
                    continue
                label = re.sub(r"\s*\.{2,}\s*$", "", " ".join(row.label.split()))
                if (
                    not _COST_COMPONENT_RE.search(label)
                    or _metric_for_label(label) in {"Cost of sales", "Operating expenses"}
                    or re.search(r"\b(?:interest|income tax|other income)\b", label, re.IGNORECASE)
                    or re.search(r"\btotal\b", label, re.IGNORECASE)
                ):
                    continue
                for year in years:
                    raw = row.values_by_year.get(year)
                    if raw is None:
                        continue
                    parsed = _decimal_value(raw)
                    if parsed is None:
                        continue
                    currency, scale = _unit_info(label, raw, table.unit_context)
                    source = SourceExcerpt(
                        page_number=table.page_number,
                        filename=document.filename,
                        document_id=document.document_id,
                        excerpt=(
                            f"Parsed statement row (table {table_index}, row {row_index}): "
                            f"{row.label}; fiscal {year}: {raw}; "
                            f"unit context: {table.unit_context or 'not stated on this page'}"
                        ),
                    )
                    candidates.setdefault((label, year), []).append(
                        {
                            "value": parsed,
                            "scope": table.scope,
                            "raw": raw,
                            "currency": currency,
                            "scale": scale,
                            "source": source,
                            "year": year,
                            "financial_source": _financial_source_reference(
                                document,
                                table.page_number,
                                table_index,
                                row_index,
                                year,
                                "amount",
                            ),
                        }
                    )

    changes = []
    older_year, newer_year = sorted(years, key=int)
    for label in {label for label, _ in candidates}:
        older = _merge_source_values(candidates.get((label, older_year), []))
        newer = _merge_source_values(candidates.get((label, newer_year), []))
        if (
            not older
            or not newer
            or older["currency"] != newer["currency"]
            or older["scale"] != newer["scale"]
        ):
            continue
        delta = newer["value"] - older["value"]
        if delta <= 0:
            continue
        changes.append(
            (
                delta,
                label,
                _trend(
                    label, {**older, "year": older_year}, {**newer, "year": newer_year}
                ).sentence,
                [older["source"], newer["source"]],
            )
        )
    return sorted(changes, key=lambda item: item[0], reverse=True)


def _merge_source_values(values: list[_ReportValue]) -> _ReportValue | None:
    """Merge duplicate table renderings when omissions are the only difference."""
    currencies = {item["currency"] for item in values if item["currency"]}
    scales = {item["scale"] for item in values if item["scale"]}
    if len({item["value"] for item in values}) != 1 or len(currencies) > 1 or len(scales) > 1:
        return None
    most_explicit = max(
        values,
        key=lambda item: bool(item["currency"]) + bool(item["scale"]),
    )
    return {
        **most_explicit,
        "currency": next(iter(currencies), None),
        "scale": next(iter(scales), None),
    }


def _trend(metric: str, older: _ReportValue, newer: _ReportValue) -> StatementTrend:
    change = newer["value"] - older["value"]
    older_abs = abs(older["value"])
    percent = (abs(change) / older_abs * Decimal(100)) if older_abs else None
    amount = _value_text(_format_display_decimal(abs(change)), newer["currency"], newer["scale"])
    direction = "increased" if change > 0 else "decreased" if change < 0 else "was unchanged"
    earlier = _value_text(older["raw"], older["currency"], older["scale"])
    later = _value_text(newer["raw"], newer["currency"], newer["scale"])
    relative_calculation = None
    if change == 0:
        text = f"{metric} was unchanged from fiscal {older['year']} to fiscal {newer['year']} at {later}"
        delta = "Unchanged"
    else:
        text = (
            f"{metric} {direction} by {amount} from {earlier} in fiscal {older['year']} "
            f"to {later} in fiscal {newer['year']}"
        )
        sign = "+" if change > 0 else "−"
        delta = sign + amount
        if percent is not None:
            relative = _format_decimal(percent.quantize(Decimal("0.1"), rounding=ROUND_HALF_EVEN))
            text += f" ({relative}% relative to the earlier value)"
            delta += f" ({sign}{relative}%)"
            relative_calculation = CalculationProvenance(
                formula=(f"abs({newer['value']} - {older['value']}) / abs({older['value']}) * 100"),
                inputs=[_reported_input(metric, older), _reported_input(metric, newer)],
                result_value=_format_decimal(percent),
                result_unit="%",
                display_value=relative,
                rounding="Rounded to one decimal place with Decimal ROUND_HALF_EVEN.",
            )
    return StatementTrend(
        metric=metric,
        earlier_year=older["year"],
        later_year=newer["year"],
        earlier_value=earlier,
        later_value=later,
        change=delta,
        sentence=text + ".",
        calculation=CalculationProvenance(
            formula=f"{newer['value']} - {older['value']}",
            inputs=[_reported_input(metric, older), _reported_input(metric, newer)],
            result_value=_format_decimal(change),
            result_unit=(
                "percentage_points" if metric == "Gross margin %" else _reported_unit(metric, newer)
            ),
        ),
        relative_calculation=relative_calculation,
    )


def research_profitability(
    documents: list[Document], question: str | None = None
) -> ResearchResponse:
    """Extract three statement metrics, compare periods, then report gaps."""
    report_values = {
        document.document_id: _collect_report_values(document) for document in documents
    }
    conflicts: list[EvidenceConflict] = []
    report_results: list[ResearchReportAnswer] = []
    sources_by_document: dict[str, list[SourceExcerpt]] = {}
    normalized: dict[tuple[str, str, str], _ReportValue] = {}
    report_summaries: list[str] = []
    latest_years: dict[str, list[str]] = {}

    for document in documents:
        values = report_values[document.document_id]
        years = sorted({year for _, year in values}, reverse=True)[:2]
        latest_years[document.document_id] = years
        lines: list[str] = []
        statement = StatementReview()
        report_sources: list[SourceExcerpt] = []
        missing: list[str] = []
        for metric in _METRICS:
            entries: dict[str, _ReportValue] = {}
            for year in years:
                candidates = values.get((metric, year), [])
                if not candidates:
                    continue
                # This workflow asks about company-wide profitability.
                consolidated = [item for item in candidates if item["scope"] == "consolidated"]
                candidates = consolidated or [item for item in candidates if not item["scope"]]
                if not candidates:
                    continue
                resolved = _merge_source_values(candidates)
                if resolved is None:
                    conflicts.append(
                        EvidenceConflict(
                            company_name=document.company_name or document.filename,
                            metric=metric,
                            fiscal_year=year,
                            document_ids=[document.document_id],
                            filenames=[document.filename],
                            values=[
                                _value_text(item["raw"], item["currency"], item["scale"])
                                for item in candidates
                            ],
                            unit=candidates[0]["scale"],
                        )
                    )
                    report_sources.extend(item["source"] for item in candidates)
                    continue
                chosen = resolved
                entries[year] = chosen
                normalized[(document.document_id, metric, year)] = chosen
                report_sources.extend(item["source"] for item in candidates)

            if len(entries) == 2:
                ordered = sorted(entries.values(), key=lambda item: int(item["year"]))
                older, newer = ordered
                if older["currency"] == newer["currency"] and older["scale"] == newer["scale"]:
                    trend = _trend(metric, older, newer)
                    statement.trends.append(trend)
                    lines.append(trend.sentence)
                else:
                    lines.append(
                        f"{metric}: values were found, but their printed units differ; no change was calculated."
                    )
            elif entries:
                only = next(iter(entries.values()))
                missing_year = next((year for year in years if year != only["year"]), None)
                reason = (
                    f"no fiscal {missing_year} value was extracted"
                    if missing_year
                    else "a second comparable fiscal year was not found"
                )
                lines.append(
                    f"{metric} was {_value_text(only['raw'], only['currency'], only['scale'])} "
                    f"in fiscal {only['year']}; no change was calculated because {reason}."
                )
            else:
                missing.append(metric)

        if missing:
            lines.append("Missing statement evidence: " + ", ".join(missing) + ".")
        if question and is_cost_increase_question(question):
            detailed = _cost_component_increases(document, years)
            if detailed:
                ranked = "; ".join(item[2].rstrip(".") for item in detailed[:3])
                lines.append(
                    "Largest detailed cost increases, ranked by absolute amount: " + ranked + "."
                )
                report_sources.extend(source for item in detailed[:3] for source in item[3])
            elif len(years) == 2:
                older_year, newer_year = sorted(years, key=int)
                totals = []
                for metric in ("Cost of sales", "Operating expenses"):
                    older_total = normalized.get((document.document_id, metric, older_year))
                    newer_total = normalized.get((document.document_id, metric, newer_year))
                    if (
                        older_total
                        and newer_total
                        and older_total["currency"] == newer_total["currency"]
                        and older_total["scale"] == newer_total["scale"]
                        and newer_total["value"] > older_total["value"]
                    ):
                        totals.append(
                            (
                                newer_total["value"] - older_total["value"],
                                _trend(metric, older_total, newer_total).sentence,
                            )
                        )
                totals.sort(key=lambda item: item[0], reverse=True)
                if totals:
                    lines.append(
                        "Largest reported cost increases, ranked by absolute amount: "
                        + "; ".join(item[1] for item in totals)
                        + ". Detailed expense line items were not extracted from this report."
                    )
                else:
                    lines.append(
                        "Cost increases could not be ranked because comparable cost values were not extracted."
                    )
            else:
                lines.append(
                    "Cost increases could not be ranked because two comparable fiscal years were not found."
                )
        if not lines:
            lines.append(
                "No supported revenue, operating income, or net income rows were extracted."
            )
        sentences = {trend.sentence for trend in statement.trends}
        statement.notes = [line for line in lines if line not in sentences]
        report_answer = " ".join(lines)
        report_summaries.append(f"{document.company_name or document.filename}: {report_answer}")
        # Keep citations unique by physical page and excerpt.
        unique_sources = list(
            {(source.page_number, source.excerpt): source for source in report_sources}.values()
        )
        sources_by_document[document.document_id] = unique_sources
        report_results.append(
            ResearchReportAnswer(
                document_id=document.document_id,
                filename=document.filename,
                company_name=document.company_name,
                filing_type=document.filing_type,
                fiscal_year=document.fiscal_year,
                answer=report_answer,
                statement=statement,
                found_evidence=bool(unique_sources),
                sources=unique_sources,
                method="parsed financial statement tables",
            )
        )

    scope_blocked = False
    pairwise_differences: list[NumericDifference] = []
    for first_index, first_document in enumerate(documents):
        for second_document in documents[first_index + 1 :]:
            common_years = set(latest_years[first_document.document_id]) & set(
                latest_years[second_document.document_id]
            )
            for metric in _METRICS:
                for year in sorted(common_years, key=int, reverse=True):
                    first = normalized.get((first_document.document_id, metric, year))
                    second = normalized.get((second_document.document_id, metric, year))
                    if not first or not second:
                        continue
                    if not first["scope"] or first["scope"] != second["scope"]:
                        scope_blocked = True
                        continue
                    if metric != "Gross margin %" and (not first["currency"] or not first["scale"]):
                        continue
                    if first["currency"] != second["currency"] or first["scale"] != second["scale"]:
                        continue
                    delta = first["value"] - second["value"]
                    higher = first_document if delta > 0 else second_document if delta < 0 else None
                    pairwise_differences.append(
                        NumericDifference(
                            metric=metric,
                            fiscal_year=year,
                            difference_value=_format_decimal(abs(delta)),
                            unit=first["scale"] or "reported units",
                            currency_symbol=first["currency"],
                            direction="equal"
                            if delta == 0
                            else "first_higher"
                            if delta > 0
                            else "second_higher",
                            higher_document_id=higher.document_id if higher else None,
                            higher_filename=higher.filename if higher else None,
                        )
                    )

    overall_sources = [source for result in report_results for source in result.sources]
    summary = (
        "Multi-step profitability research completed: (1) extracted revenue, gross margin and margin percentage, "
        "operating income, net income, cost of sales, and operating expenses from parsed tables; "
        "(2) compared the latest two reported fiscal "
        "years within each report when units matched; (3) compared shared fiscal years across reports "
        "only when currency and scale matched. Missing or conflicting values are shown per report.\n\n"
        + "\n".join(report_summaries)
    )
    if scope_blocked:
        summary += "\nSome cross-report differences were withheld because reporting scope was missing or differed."
    return ResearchResponse(
        answer=summary,
        found_evidence=bool(overall_sources),
        sources=overall_sources,
        method="deterministic profitability table analysis",
        reports=report_results,
        pairwise_differences=pairwise_differences,
        conflicts=conflicts,
        comparison_summary=summary,
    )
