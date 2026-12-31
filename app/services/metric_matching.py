"""Conservative aliases for common financial-statement row labels."""

from __future__ import annotations

import re
from typing import Literal

FinancialPeriodKind = Literal["flow", "point_in_time"]

_METRIC_ALIASES = {
    "revenue": (
        "revenue",
        "revenues",
        "total revenue",
        "total revenues",
    ),
    "net revenue": (
        "net sales",
        "net revenue",
        "net revenues",
        "total net revenue",
        "total net revenues",
    ),
    "net income": ("net income", "net earnings", "net earnings attributable to"),
    "diluted earnings per share": (
        "diluted earnings per share",
        "diluted earnings per common share",
        "earnings per share diluted",
        "earnings per common share diluted",
    ),
    "cash dividends paid": ("cash dividends paid", "cash paid in dividends"),
    "cash dividends per share": ("cash dividends per share", "cash dividends declared"),
    "capital expenditures": (
        "capital expenditures",
        "capital expenditure",
        "additions to property plant and equipment",
        "add to property plant and equipment",
    ),
    "selling general and administrative": (
        "selling general and administrative",
        "selling general and administrative expenses",
        "selling general and administrative expenses sga",
        "sga expenses",
    ),
    "operating income margin": ("operating income margin",),
    "long-term debt": (
        "long-term debt and other borrowings including current portion",
        "long-term debt and other borrowings including the current portion",
    ),
    "short-term investments": ("short-term investments", "less short-term investments"),
    "gross profit": ("gross profit", "gross margin"),
    "operating income": (
        "operating income",
        "income from operations",
        "operating profit",
    ),
    "cost of sales": (
        "cost of sales",
        "cost of revenue",
        "cost of revenues",
        "cost of products sold",
    ),
    "research and development": (
        "research and development",
        "research and development expense",
        "research and development expenses",
        "research and development costs",
        "r&d",
    ),
    "total assets": ("total assets", "assets, total"),
    "total liabilities": ("total liabilities", "liabilities, total"),
    "operating cash flow": (
        "operating cash flow",
        "cash from operations",
        "net cash provided by operating activities",
        "net cash from operating activities",
        "provide from operating activities",
        "provided from operating activities",
    ),
    "investing cash flow": (
        "investing cash flow",
        "net cash used in investing activities",
        "used in investing activities",
    ),
    "operating loss": (
        "loss from operations",
        "net loss from operations",
        "operating loss",
    ),
}

_PERIOD_KIND_BY_METRIC: dict[str, FinancialPeriodKind] = {
    **dict.fromkeys(
        (
            "revenue",
            "net revenue",
            "net income",
            "diluted earnings per share",
            "cash dividends paid",
            "cash dividends per share",
            "capital expenditures",
            "selling general and administrative",
            "operating income margin",
            "gross profit",
            "operating income",
            "cost of sales",
            "research and development",
            "operating cash flow",
            "investing cash flow",
            "operating loss",
            "gross margin",
            "total gross margin",
            "gross margin percentage",
            "total gross margin percentage",
            "gross margin %",
        ),
        "flow",
    ),
    **dict.fromkeys(
        ("total assets", "total liabilities", "long-term debt", "short-term investments"),
        "point_in_time",
    ),
}


def _normalized_words(text: str) -> str:
    without_short_annotations = re.sub(r"\([^)]{1,8}\)", " ", text)
    return " ".join(re.findall(r"[a-z0-9]+", without_short_annotations.casefold()))


def canonical_metric(text: str, *, section: str | None = None) -> str | None:
    """Canonicalize a full row label, allowing only a leading 'total'."""
    normalized = _normalized_words(text)
    if section == "per_share" and not re.search(r"\bper (?:common )?share\b", normalized):
        return None
    if normalized.startswith("net earnings attributable to noncontrolling interests"):
        return "noncontrolling interests net earnings"
    if normalized.startswith("net earnings attributable to "):
        return "net income"
    if re.search(
        r"\b(?:cash|cash dividends)\b.*\b(?:pay|paid|payment)\b.*\bdividends?\b", normalized
    ):
        return "cash dividends paid"
    for canonical, aliases in _METRIC_ALIASES.items():
        for alias in aliases:
            normalized_alias = _normalized_words(alias)
            if normalized == normalized_alias or normalized == f"total {normalized_alias}":
                return canonical
    return None


def period_kind_for_metric(metric: str) -> FinancialPeriodKind | None:
    """Classify supported metrics; leave unfamiliar labels unclassified."""
    canonical = canonical_metric(metric)
    key = canonical or _normalized_words(metric)
    return _PERIOD_KIND_BY_METRIC.get(key)


def metric_matches_question(question: str, row_label: str) -> bool:
    """Match an exact row phrase or one of the explicitly supported aliases."""
    normalized_question = _normalized_words(question)
    question_metric = None
    question_aliases = sorted(
        (
            (canonical, _normalized_words(alias))
            for canonical, aliases in _METRIC_ALIASES.items()
            for alias in aliases
        ),
        key=lambda item: len(item[1]),
        reverse=True,
    )
    for canonical, alias in question_aliases:
        if re.search(rf"\b{re.escape(alias)}\b", normalized_question):
            question_metric = canonical
            break
    if (
        question_metric is None
        and "cash" in normalized_question
        and re.search(r"\b(?:pay|paid|payment)\b.*\bdividends?\b", normalized_question)
    ):
        question_metric = "cash dividends paid"
    row_metric = canonical_metric(row_label)
    if question_metric is not None:
        return row_metric == question_metric

    question_words = _normalized_words(question).split()
    row_words = _normalized_words(row_label).split()
    if row_words and any(
        question_words[index : index + len(row_words)] == row_words
        for index in range(len(question_words) - len(row_words) + 1)
    ):
        return True

    row_metric = canonical_metric(row_label)
    if row_metric is None:
        return False
    question_metrics = {
        canonical
        for canonical, aliases in _METRIC_ALIASES.items()
        for alias in aliases
        if any(
            question_words[index : index + len(alias_words)] == alias_words
            for alias_words in [alias.split()]
            for index in range(len(question_words) - len(alias_words) + 1)
        )
    }
    return row_metric in question_metrics


def is_quarter_specific(question: str) -> bool:
    """Identify explicit quarter requests so annual rows cannot answer them."""
    return bool(
        re.search(
            r"\bq[1-4](?:\s|[-/])\d{4}\b"
            r"|\b(?:first|second|third|fourth)\s+quarter\b"
            r"|\bquarterly\b|\bthree\s+months\s+ended\b",
            question,
            re.IGNORECASE,
        )
    )


def is_calendar_year_specific(question: str) -> bool:
    """Identify calendar-year wording that annual fiscal columns cannot satisfy."""
    return bool(re.search(r"\bcalendar\s+year\b", question, re.IGNORECASE))


def asks_for_narrative_comparison(question: str) -> bool:
    """Detect cross-report questions needing qualitative synthesis."""
    return bool(
        re.search(
            r"\b(?:risk|risks|why|driver|drivers|cause|causes|trend|trends|"
            r"increased|decreased|rose|fell|changed|change|caused|causing|led\s+to|"
            r"identified|describe|describes|reason|reasons|similar|different|"
            r"difference|explain|explanation)\b",
            question,
            re.IGNORECASE,
        )
    )


def is_risk_question(question: str) -> bool:
    """Recognize questions that should favor annual-report risk disclosures."""
    return bool(
        re.search(
            r"\b(?:risk(?:s|y)?|uncertaint(?:y|ies)|threats?|exposures?)\b",
            question,
            re.IGNORECASE,
        )
    )


def risk_retrieval_query(question: str) -> str:
    """Anchor risk searches on the language used in annual-report disclosures."""
    if not is_risk_question(question):
        return question
    return f"{question} risk factors material adverse effect uncertainty"
