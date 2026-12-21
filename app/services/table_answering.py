"""Deterministic answers from parsed financial statement tables."""

import re
from dataclasses import replace
from decimal import Decimal

from app.schemas.answers import AnswerResponse, FinancialFact, SourceExcerpt
from app.services.answer_validation import (
    _metric_scope_matches_question,
    _numbers,
)
from app.services.financial_table_parser import PositionedYearTable
from app.services.metric_matching import (
    canonical_metric,
    is_calendar_year_specific,
    is_quarter_specific,
    metric_matches_question,
    period_kind_for_metric,
)

_ROW_MATCH_STOP_WORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "by",
    "did",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "of",
    "on",
    "the",
    "to",
    "was",
    "were",
    "what",
    "when",
    "which",
    "with",
    "during",
    "fiscal",
    "year",
    "years",
    "ended",
    "percent",
    "percentage",
}

_MONTH_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)

_TABLE_MONTH_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


def _row_match_sequence(text: str) -> list[str]:
    """Return normalized non-stopword tokens in their original order."""
    tokens = re.findall(r"[a-z0-9]+", text.casefold())
    sequence = []
    for token in tokens:
        if token in _ROW_MATCH_STOP_WORDS or len(token) < 2:
            continue
        if token == "declared":
            token = "declare"
        elif len(token) > 4 and token.endswith("ies"):
            token = token[:-3] + "y"
        elif len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
            token = token[:-1]
        sequence.append(token)
    return sequence


def _normalize_table_label(text: str) -> str:
    """Repair the split initial capitals occasionally produced by PDF extraction."""
    return re.sub(r"\b([A-Z])\s+([a-z]{2,})\b", r"\1\2", text)


def _statement_kind_for_question(question: str) -> str:
    if re.search(
        r"\b(?:cash flow|operating activities|investing activities|capital expenditures?|"
        r"additions? to property|cash dividends paid)\b",
        question,
        re.IGNORECASE,
    ):
        return "cash_flows"
    if re.search(
        r"\b(?:assets?|liabilities|debt|short[- ]term investments|cash and cash equivalents)\b",
        question,
        re.IGNORECASE,
    ):
        return "balance_sheets"
    return "earnings"


def _statement_source_rank(question: str, excerpt: str) -> int:
    kind = _statement_kind_for_question(question)
    text = excerpt.casefold()
    titles = {
        "cash_flows": r"consolidated statements? of cash flows",
        "balance_sheets": r"consolidated (?:balance sheets?|statements? of financial position)",
        "earnings": r"consolidated statements? of (?:earnings|income|operations)",
    }
    if re.search(titles[kind], text):
        return 3
    if kind == "earnings" and re.search(r"consolidated results of operations", text):
        return 2
    return 0


def _positioned_year_table_answer(
    question: str,
    sources: list[SourceExcerpt],
    financial_tables: list[PositionedYearTable],
) -> AnswerResponse | None:
    """Answer when a question uniquely names a parsed row and its year column."""
    if is_quarter_specific(question):
        return None
    if re.search(
        r"\b(?:how\s+many|number\s+of|count\s+of)\b.{0,50}\b(?:stores?|outlets?)\b|\bstore\s+count\b",
        question,
        re.IGNORECASE,
    ):
        return None
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    if not years:
        return None
    if is_calendar_year_specific(question):
        # A Dec 31 year-end statement can support a calendar-year request;
        # a fiscal column alone cannot. Validate the dated statement header
        # on the very page from which the parsed table came.
        for year in years:
            year_end = re.compile(
                rf"\byears?\s+ended\s+(?:December\s+31|12/31)[,\s]+{year}\b",
                re.IGNORECASE,
            )
            if not any(
                source.page_number == table.page_number and year_end.search(source.excerpt)
                for table in financial_tables
                for source in sources
            ):
                return None
    asks_for_percentage = bool(re.search(r"%|\bpercent(?:age)?\b", question, re.IGNORECASE))
    equivalent_sources: list[SourceExcerpt] = []
    candidates = []
    for table in financial_tables:
        source = next(
            (item for item in sources if item.page_number == table.page_number),
            None,
        )
        if source is None:
            continue
        if (
            re.search(r"\bconsolidated\b", question, re.IGNORECASE)
            and re.search(r"\bsegment\b", source.excerpt, re.IGNORECASE)
            and not re.search(
                r"consolidated\s+(?:statements|results)", source.excerpt, re.IGNORECASE
            )
        ):
            continue
        table = _apply_filing_fiscal_year(table, source, question)
        for row in table.rows:
            if row.section == "per_share" and not re.search(
                r"\b(?:per\s+(?:common\s+)?share|earnings\s+per\s+share|eps)\b",
                question,
                re.IGNORECASE,
            ):
                continue
            # Parenthetical row annotations often contain units or footnote
            # markers. Keep short abbreviations such as SG&A, but omit longer
            # explanatory notes such as "(% of net sales)".
            label_for_match = _normalize_table_label(
                re.sub(r"\((?=[^)]{8,}\))[^)]*\)", " ", row.label)
            )
            if (
                re.search(r"\b(?:per\s+share|eps)\b", question, re.IGNORECASE)
                and row.section != "per_share"
                and not re.search(
                    r"\b(?:per\s+(?:common\s+)?share|eps)\b",
                    label_for_match,
                    re.IGNORECASE,
                )
                and not (
                    "dividend" in question.casefold()
                    and "per share" in question.casefold()
                    and "dividend" in label_for_match.casefold()
                )
            ):
                continue
            row_terms = _row_match_sequence(label_for_match)
            if row_terms and metric_matches_question(question, label_for_match):
                has_percentage_values = row.percentages_by_year is not None or any(
                    "%" in value for value in row.values_by_year.values()
                )
                if asks_for_percentage and not has_percentage_values:
                    continue
                candidate_values = (
                    row.percentages_by_year
                    if asks_for_percentage and row.percentages_by_year is not None
                    else row.values_by_year
                )
                if any(year not in table.years or year not in candidate_values for year in years):
                    continue
                candidates.append(
                    (
                        len(row_terms),
                        _statement_source_rank(question, source.excerpt),
                        table,
                        row,
                    )
                )
    if not candidates:
        return None

    strongest = max((score, rank) for score, rank, _, _ in candidates)
    best = [(table, row) for score, rank, table, row in candidates if (score, rank) == strongest]
    # Multiple pages can contain the same row label. Prefer a table that
    # explicitly declares its scale (for example, "in millions") over a
    # table-like prose fragment with no unit heading. If the evidence is still
    # tied, keep abstaining rather than guessing which occurrence was intended.
    if len(best) > 1:
        has_explicit_unit = [
            (table, row)
            for table, row in best
            if table.unit_context
            and re.search(
                r"\bin\s+(?:millions?|thousands?|billions?)\b",
                table.unit_context,
                re.IGNORECASE,
            )
        ]
        if has_explicit_unit:
            best = has_explicit_unit
    if len(best) > 1:
        normalized_candidates = []
        for table, row in best:
            scale_match = re.search(
                r"\bin\s+(millions?|thousands?|billions?)\b",
                table.unit_context or "",
                re.IGNORECASE,
            )
            selected_values = (
                row.percentages_by_year
                if asks_for_percentage and row.percentages_by_year is not None
                else row.values_by_year
            )
            if scale_match is None or any(
                year not in table.years or year not in selected_values for year in years
            ):
                return None
            normalized_candidates.append(
                (table, row, selected_values, scale_match.group(1).casefold().rstrip("s"))
            )

        conflicting_years = []
        for year in years:
            signatures = {
                (
                    re.sub(r"[$€£¥,\s]", "", values[year]).casefold(),
                    scale,
                )
                for _, _, values, scale in normalized_candidates
            }
            if len(signatures) > 1:
                conflicting_years.append(year)

        if conflicting_years:
            label = normalized_candidates[0][1].label.split("(", maxsplit=1)[0].strip()
            details = []
            for year in conflicting_years:
                year_values = [
                    f"{values[year]} ({scale}; page {table.page_number})"
                    for table, _, values, scale in normalized_candidates
                ]
                details.append(f"{year}: " + " versus ".join(year_values))
            sources_with_rows = [
                SourceExcerpt(
                    page_number=table.page_number,
                    excerpt=(
                        f"Conflicting parsed table row: {row.label}; "
                        + "; ".join(f"{year}: {values[year]}" for year in conflicting_years)
                        + f"; unit context: {table.unit_context}"
                    ),
                )
                for table, row, values, _ in normalized_candidates
            ]
            conflict_facts = []
            for table, row, values, scale in normalized_candidates:
                for year in conflicting_years:
                    raw_value = values[year]
                    currency_match = re.match(r"([$€£¥])\s*", raw_value)
                    conflict_facts.append(
                        FinancialFact(
                            metric=canonical_metric(row.label)
                            or " ".join(row.label.casefold().split()),
                            fiscal_year=year,
                            raw_value=raw_value,
                            unit=scale,
                            currency_symbol=currency_match.group(1) if currency_match else None,
                            page_number=table.page_number,
                            unit_context=table.unit_context,
                            period_kind=table.period_kind
                            or period_kind_for_metric(canonical_metric(row.label) or row.label),
                            scope=table.scope,
                        )
                    )
            return AnswerResponse(
                answer=(
                    f"The retrieved tables report conflicting values for {label}: "
                    + "; ".join(details)
                    + ". Check the cited table rows before relying on either value."
                ),
                found_evidence=True,
                sources=sources_with_rows,
                method="conflicting table evidence",
                financial_facts=conflict_facts,
            )
        # If all equally strong, explicitly scaled rows agree for every
        # requested year, answer from the shared value and retain all distinct
        # page citations instead of falling through to model generation.
        primary_table, primary_row, _, _ = normalized_candidates[0]
        equivalent_sources = [
            SourceExcerpt(
                page_number=table.page_number,
                excerpt=(
                    f"Matching parsed table row: {row.label}; "
                    + "; ".join(f"{year}: {values[year]}" for year in years)
                    + f"; unit context: {table.unit_context}"
                ),
            )
            for table, row, values, _ in normalized_candidates[1:]
            if table.page_number != primary_table.page_number
        ]
        best = [(primary_table, primary_row)]
    if len(best) != 1:
        return None
    table, row = best[0]
    selected_values = (
        row.percentages_by_year
        if asks_for_percentage and row.percentages_by_year is not None
        else row.values_by_year
    )
    if any(year not in table.years or year not in selected_values for year in years):
        return None

    label = _normalize_table_label(row.label.split("(", maxsplit=1)[0].strip().rstrip(".,;:"))
    is_percentage = any("%" in selected_values[year] for year in years)
    is_per_share = bool(re.search(r"\bper\s+(?:common\s+)?share\b", row.label, re.IGNORECASE))
    is_per_unit = "per square foot" in row.label.casefold()
    is_count = any(term in row.label.casefold() for term in ("number of stores", "facilities"))
    has_millions = bool(
        re.search(r"\bin\s+millions?\b", row.label, re.IGNORECASE)
        or (
            table.unit_context
            and re.search(r"\bin\s+millions?\b", table.unit_context, re.IGNORECASE)
        )
    )
    has_thousands = bool(
        re.search(r"\bin\s+thousands?\b", row.label, re.IGNORECASE)
        or (
            table.unit_context
            and re.search(r"\bin\s+thousands?\b", table.unit_context, re.IGNORECASE)
        )
    )
    has_billions = bool(
        re.search(r"\bin\s+billions?\b", row.label, re.IGNORECASE)
        or (
            table.unit_context
            and re.search(r"\bin\s+billions?\b", table.unit_context, re.IGNORECASE)
        )
    )

    def render_value(year: str) -> str:
        raw = " ".join(selected_values[year].split())
        if raw in {"—", "–"}:
            return "reported as —"
        if is_percentage:
            return re.sub(r"\s+", "", raw)
        if is_per_share or is_per_unit or is_count:
            return re.sub(r"\$\s*", "$", raw)
        if has_millions or has_thousands or has_billions:
            amount = re.sub(r"\$\s*", "", raw)
            amount = re.sub(r"\s+", "", amount)
            unit = "billion" if has_billions else "million" if has_millions else "thousand"
            return f"{('$' if '$' in raw else '')}{amount} {unit}"
        return re.sub(r"\$\s*", "$", raw)

    rendered_values = [render_value(year) for year in years]
    if is_percentage:
        unit_phrase = ""
    elif is_per_share:
        unit_phrase = " per share"
    elif is_per_unit:
        unit_phrase = " per square foot"
    else:
        unit_phrase = ""
    period_label = "calendar year" if is_calendar_year_specific(question) else "fiscal"
    if len(years) == 1:
        answer = f"{label} was {rendered_values[0]}{unit_phrase} in {period_label} {years[0]}."
    else:
        answer = (
            f"{label} was {rendered_values[0]}{unit_phrase} in {period_label} {years[0]} "
            f"and {rendered_values[1]}{unit_phrase} in {period_label} {years[1]}."
        )

    evidence = "Reconstructed from the cited PDF table row: " + row.label + "; "
    evidence += "; ".join(f"{year}: {selected_values[year]}" for year in years)
    if table.unit_context:
        evidence += f"; table unit context: {table.unit_context}"
    answer_sources = [SourceExcerpt(page_number=table.page_number, excerpt=evidence)]
    cited_pages = {table.page_number}
    for equivalent_source in equivalent_sources:
        if equivalent_source.page_number not in cited_pages:
            answer_sources.append(equivalent_source)
            cited_pages.add(equivalent_source.page_number)
    normalized_metric = (
        canonical_metric(row.label) or re.sub(r"[^a-z0-9]+", " ", row.label.casefold()).strip()
    )
    financial_facts = []
    for year in years:
        raw_value = " ".join(selected_values[year].split())
        currency_match = re.match(r"([$€£¥])\s*", raw_value)
        financial_facts.append(
            FinancialFact(
                metric=normalized_metric,
                fiscal_year=year,
                raw_value=raw_value,
                unit=(
                    "percentage_points"
                    if is_percentage
                    else "billion"
                    if has_billions
                    else "million"
                    if has_millions
                    else "thousand"
                    if has_thousands
                    else "per share"
                    if is_per_share
                    else "per square foot"
                    if is_per_unit
                    else None
                ),
                currency_symbol=currency_match.group(1) if currency_match else None,
                is_percentage=is_percentage,
                page_number=table.page_number,
                unit_context=table.unit_context,
                period_kind=table.period_kind or period_kind_for_metric(normalized_metric),
                scope=table.scope,
            )
        )
    return AnswerResponse(
        answer=answer,
        found_evidence=True,
        sources=answer_sources,
        method="position-aware year-column table lookup",
        financial_facts=financial_facts,
    )


def _statement_row_answer(question: str, sources: list[SourceExcerpt]) -> AnswerResponse | None:
    """Read exact statement rows, matching fiscal-year labels to table columns."""
    specs = (
        ("total net revenues", r"\btotal net revenues\s+", "earnings", "amount"),
        ("company-operated store revenue", r"\bcompany-operated stores\s+", "earnings", "amount"),
        ("licensed store revenue", r"\blicensed stores\s+", "earnings", "amount"),
        ("other net revenues", r"\bother\s+", "earnings", "amount"),
        (
            "product and distribution costs",
            r"\bproduct and distribution costs\s+",
            "earnings",
            "amount",
        ),
        ("store operating expenses", r"\bstore operating expenses\s+", "earnings", "amount"),
        ("operating income", r"\boperating income\s+", "earnings", "amount"),
        (
            "net earnings attributable",
            r"\bnet earnings attributable to [^$\d\n]{1,60}?\s+(?=\$?\s*\d)",
            "earnings",
            "amount",
        ),
        (
            "diluted earnings per share",
            r"\bearnings per share\s*[–-]\s*diluted\s+",
            "earnings",
            "per_share",
        ),
        (
            "capital expenditures",
            r"\badditions to property, plant and equipment\s+",
            "cash flows",
            "absolute_amount",
        ),
        ("cash dividends paid", r"\bcash dividends paid\s+", "cash flows", "amount"),
        ("gross profit", r"\bgross profit\s+", "earnings", "amount"),
        ("gross margin", r"\bgross margin\s+", "earnings", "margin"),
        (
            "net cash provided by operating activities",
            r"\bnet cash provided by operating activities\s+",
            "cash flows",
            "amount",
        ),
        ("capital expenditures", r"\bcapital expenditures\s+", "cash flows", "amount"),
        (
            "net cash used in investing activities",
            r"\bnet cash used in investing activities\s+",
            "cash flows",
            "amount",
        ),
    )
    question_text = question.casefold()
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    if not years:
        return None

    for metric, row_regex, statement_kind, value_kind in specs:
        if metric == "net cash provided by operating activities":
            metric_requested = (
                "net cash" in question_text
                and "operating" in question_text
                and "activities" in question_text
                and re.search(r"\bprovid(?:e|ed)\b", question_text) is not None
            )
        elif metric == "net cash used in investing activities":
            metric_requested = (
                "net cash" in question_text
                and "investing" in question_text
                and "activities" in question_text
                and re.search(r"\bused\b", question_text) is not None
            )
        elif metric == "other net revenues":
            metric_requested = (
                "other" in question_text
                and "revenue" in question_text
                and any(
                    term in question_text for term in ("line item", "net revenues", "net revenue")
                )
            )
        elif metric == "diluted earnings per share":
            metric_requested = "diluted" in question_text and "share" in question_text
        elif metric == "net earnings attributable":
            metric_requested = "net earnings attributable to" in question_text
        elif metric == "capital expenditures":
            metric_requested = "capital expenditure" in question_text or (
                "add" in question_text
                and "property" in question_text
                and "equipment" in question_text
            )
        elif metric == "cash dividends paid":
            metric_requested = (
                "cash" in question_text
                and "dividend" in question_text
                and re.search(r"\b(?:pay|paid|payment)\b", question_text) is not None
            )
        else:
            metric_requested = metric in question_text
        if not metric_requested:
            continue

        for source in sources:
            text = source.excerpt
            lowered = text.casefold()
            expected_titles = (
                f"consolidated statements of {statement_kind}",
                "consolidated results of operations",
            )
            if "in millions" not in lowered:
                continue
            if "% of net sales" in lowered:
                continue
            match = re.search(row_regex, text, re.IGNORECASE)
            if match is None:
                continue
            title_positions = [lowered.find(title) for title in expected_titles]
            if not any(0 <= position < 500 for position in title_positions):
                continue
            fiscal_columns = _table_fiscal_year_columns(text, match.start(), sources)
            if not fiscal_columns or any(year not in fiscal_columns for year in years):
                continue

            # Take only values following this row label. Amounts and percentages
            # alternate in the statements of earnings, so gross margin has a
            # separate column selection below.
            raw_values = [
                value.group(1).replace(",", "")
                for value in re.finditer(
                    r"\(?\s*\$?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*\)?",
                    text[match.end() : match.end() + 180],
                )
            ]
            if value_kind == "margin":
                raw_values = raw_values[1::2]
            elif value_kind == "absolute_amount":
                raw_values = [str(abs(Decimal(value))) for value in raw_values]
            if len(raw_values) < len(fiscal_columns):
                continue
            values = dict(zip(fiscal_columns, raw_values, strict=False))
            ordered_values = [values[year] for year in years]
            if not _metric_scope_matches_question(
                question, text[match.start() : match.end() + 120], metric
            ):
                continue

            if value_kind == "margin":
                if not re.search(r"\b(?:percent|percentage|%)\b", question_text):
                    continue
                rendered = [f"{value}%" for value in ordered_values]
                unit_phrase = "gross margin as a percentage of sales"
            elif value_kind == "per_share":
                rendered = [f"${value}" for value in ordered_values]
                unit_phrase = "diluted earnings per share"
            elif value_kind == "absolute_amount":
                rendered = [f"${format(Decimal(value), ',f')} million" for value in ordered_values]
                unit_phrase = "capital expenditures"
            else:
                rendered = [f"${format(Decimal(value), ',f')} million" for value in ordered_values]
                unit_phrase = metric
            if len(years) == 1:
                answer = f"{unit_phrase.capitalize()} was {rendered[0]} in fiscal {years[0]}."
            else:
                answer = (
                    f"{unit_phrase.capitalize()} was {rendered[0]} in fiscal {years[0]} "
                    f"and {rendered[1]} in fiscal {years[1]}."
                )
            return AnswerResponse(
                answer=answer,
                found_evidence=True,
                sources=[source],
                method="deterministic financial-statement row extraction",
            )
    return None


def _company_operated_revenue_share_answer(
    question: str, sources: list[SourceExcerpt]
) -> AnswerResponse | None:
    """Extract an explicitly reported company-operated revenue share."""
    query = question.casefold()
    asks_for_share = any(term in query for term in ("share", "percent", "percentage", "%"))
    if not asks_for_share or "company-operated" not in query or "revenue" not in query:
        return None
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    for source in sources:
        match = re.search(
            r"revenue from company-operated stores accounted for\s+(\d+(?:\.\d+)?)%"
            r"\s+of total net revenues during fiscal\s+(20\d{2})",
            source.excerpt,
            re.IGNORECASE,
        )
        if match is None or (years and match.group(2) not in years):
            continue
        year = match.group(2)
        return AnswerResponse(
            answer=(
                f"Company-operated stores accounted for {match.group(1)}% of "
                f"total net revenues in fiscal {year}."
            ),
            found_evidence=True,
            sources=[source],
            method="deterministic disclosed revenue-share extraction",
        )
    return None


def _roic_table_answer(question: str, sources: list[SourceExcerpt]) -> AnswerResponse | None:
    """Read fiscal-year ROIC values from the report's reconciliation table."""
    if not re.search(r"\b(?:roic|return on invested capital)\b", question, re.IGNORECASE):
        return None
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    if not years:
        return None
    for source in sources:
        text = source.excerpt
        if "calculation of return on invested capital" not in text.casefold():
            continue
        matches = list(re.finditer(r"\breturn on invested capital\s+", text, re.IGNORECASE))
        selected = None
        for match in reversed(matches):
            columns = _table_fiscal_year_columns(text, match.start(), sources)
            if not columns:
                year_matches = list(
                    re.finditer(
                        r"\b(?:19|20)\d{2}\b", text[max(0, match.start() - 1_000) : match.start()]
                    )
                )
                for index in range(len(year_matches) - 3, -1, -1):
                    candidate = [item.group(0) for item in year_matches[index : index + 3]]
                    if len(candidate) == 3 and all(
                        int(candidate[offset]) - 1 == int(candidate[offset + 1])
                        for offset in (0, 1)
                    ):
                        columns = candidate
                        break
            values = [
                value.replace(",", "")
                for value in re.findall(
                    r"\b(\d+(?:\.\d+)?)\s*%", text[match.end() : match.end() + 100]
                )
            ]
            if columns and all(year in columns for year in years) and len(values) >= len(columns):
                selected = columns, values
                break
        if selected is None:
            continue
        columns, values = selected
        by_year = dict(zip(columns, values, strict=False))
        rendered = [f"{by_year[year]}%" for year in years]
        if len(years) == 1:
            answer = f"Return on invested capital was {rendered[0]} in fiscal {years[0]}."
        else:
            answer = (
                "Return on invested capital was "
                + " and ".join(
                    f"{value} in fiscal {year}" for year, value in zip(years, rendered, strict=True)
                )
                + "."
            )
        return AnswerResponse(
            answer=answer,
            found_evidence=True,
            sources=[source],
            method="deterministic ROIC table extraction",
        )
    return None


def _product_category_sales_answer(
    question: str, sources: list[SourceExcerpt]
) -> AnswerResponse | None:
    """Extract product-category sales with fiscal labels aligned to table dates."""
    if not re.search(r"\b(?:sales|revenue)\b", question, re.IGNORECASE):
        return None
    categories = (
        "seasonal & outdoor living",
        "building materials",
        "rough plumbing",
        "lawn & garden",
        "kitchens & bath",
        "appliances",
        "lumber",
        "hardware",
        "paint",
        "millwork",
        "tools",
        "electrical",
        "flooring",
        "decor",
    )
    question_text = question.casefold().replace("and", "&")
    category = next((name for name in categories if name in question_text), None)
    if category is None:
        return None
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    if not years:
        return None
    for source in sources:
        text = source.excerpt
        if "sales by product category" not in text.casefold():
            continue
        row = re.search(rf"\b{re.escape(category)}\s+", text, re.IGNORECASE)
        if row is None:
            continue
        columns = _table_fiscal_year_columns(text, row.start(), sources)
        if not columns or any(year not in columns for year in years):
            continue
        row_values = re.findall(
            r"\b(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\b",
            text[row.end() : row.end() + 150],
        )
        values = [value.replace(",", "") for value in row_values[::2]]
        if len(values) < len(columns):
            continue
        by_year = dict(zip(columns, values, strict=False))
        rendered = [f"${int(by_year[year]):,} million" for year in years]
        if len(years) == 1:
            answer = f"{category.title()} sales were {rendered[0]} in fiscal {years[0]}."
        else:
            answer = (
                "; ".join(
                    f"{category.title()} sales were {value} in fiscal {year}"
                    for year, value in zip(years, rendered, strict=True)
                )
                + "."
            )
        return AnswerResponse(
            answer=answer,
            found_evidence=True,
            sources=[source],
            method="deterministic product-category sales table extraction",
        )
    return None


def _format_numeric_cell(value: str) -> str:
    """Add readable thousands separators without rounding the source value."""
    return format(Decimal(value.replace(",", "")), ",f")


def _fiscal_year_end_dates(sources: list[SourceExcerpt]) -> dict[str, str]:
    """Read report-specific crosswalks where fiscal years end in the next calendar year."""
    combined_text = " ".join(source.excerpt for source in sources)
    pattern = re.compile(
        r"\bfor the years?\s+(.{1,100}?)\s+represent\s+(?:the\s+)?fiscal years ended\s+(.{1,180}?),\s*respectively\b",
        re.IGNORECASE,
    )
    for match in pattern.finditer(combined_text):
        years = re.findall(r"\b(?:19|20)\d{2}\b", match.group(1))
        dates = _MONTH_DATE_RE.findall(match.group(2))
        if years and len(years) == len(dates):
            return {year: _period_key(date) for year, date in zip(years, dates, strict=True)}
    return {}


def _apply_filing_fiscal_year(
    table: PositionedYearTable, source: SourceExcerpt, question: str
) -> PositionedYearTable:
    """Map next-calendar-year statement dates to the uploaded fiscal year."""
    if is_calendar_year_specific(question) or _TABLE_MONTH_DATE_RE.search(question):
        return table
    filing_year = re.search(r"fiscal-year filing=((?:19|20)\d{2})", source.excerpt, re.IGNORECASE)
    if not filing_year or not re.search(
        r"\b(?:fiscal\s+)?years?\s+ended\b", source.excerpt, re.IGNORECASE
    ):
        return table
    fiscal_year = int(filing_year.group(1))
    if not table.years or max(map(int, table.years)) != fiscal_year + 1:
        return table

    year_map = {year: str(int(year) - 1) for year in table.years}
    rows = tuple(
        replace(
            row,
            values_by_year={year_map[year]: value for year, value in row.values_by_year.items()},
            percentages_by_year=(
                {year_map[year]: value for year, value in row.percentages_by_year.items()}
                if row.percentages_by_year is not None
                else None
            ),
        )
        for row in table.rows
    )
    return replace(table, years=tuple(year_map[year] for year in table.years), rows=rows)


def _period_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.casefold())


def _table_fiscal_year_columns(
    text: str,
    row_start: int,
    sources: list[SourceExcerpt],
) -> list[str]:
    """Return the fiscal-year labels in table-column order, or fail closed."""
    prefix = text[:row_start]
    date_markers = list(re.finditer(r"\b(?:fiscal\s+)?y\s*ears?\s+ended\b", prefix, re.IGNORECASE))
    for marker in reversed(date_markers):
        if row_start - marker.end() > 2_000:
            continue
        date_text = prefix[marker.end() :]
        dates = _TABLE_MONTH_DATE_RE.findall(date_text)
        if not dates:
            continue
        fiscal_end_dates = _fiscal_year_end_dates(sources)
        reverse_map = {date: year for year, date in fiscal_end_dates.items()}
        columns = [reverse_map.get(_period_key(date)) for date in dates[:3]]
        if all(columns):
            return list(dict.fromkeys(year for year in columns if year is not None))
        # Abbreviated fiscal-year-end dates can use their printed year directly;
        # full dates need an explicit fiscal-year crosswalk.
        if re.search(r"\bfiscal\s+y\s*ears?\s+ended\b", prefix, re.IGNORECASE) and re.search(
            r"\b(?:Sep|Oct|Nov|Dec)\s+\d{1,2},?\s+(?:19|20)\d{2}\b",
            date_text,
            re.IGNORECASE,
        ):
            year_columns = []
            for date in dates:
                match = re.search(r"(?:19|20)\d{2}", date)
                if match is None:
                    return []
                year_columns.append(match.group(0))
            return list(dict.fromkeys(year_columns))
        return []

    # Statements that print fiscal years directly (rather than ending dates)
    # are safe to map by their explicit, adjacent year labels.
    year_matches = list(re.finditer(r"\b(?:19|20)\d{2}\b", prefix[-300:]))
    for index in range(len(year_matches) - 3, -1, -1):
        year_columns = [match.group(0) for match in year_matches[index : index + 3]]
        if len(year_columns) == 3 and all(
            int(year_columns[offset]) - 1 == int(year_columns[offset + 1]) for offset in (0, 1)
        ):
            return year_columns
    return []


def _store_count_table_answer(question: str, sources: list[SourceExcerpt]) -> AnswerResponse | None:
    """Read a state-level store count only from a state/store-count table."""
    if not re.search(r"\b(?:how many|number of|count of)\b", question, re.IGNORECASE):
        return None
    if not re.search(r"\b(?:stores?|outlets?)\b", question, re.IGNORECASE):
        return None
    states = (
        "alabama",
        "alaska",
        "arizona",
        "arkansas",
        "california",
        "colorado",
        "connecticut",
        "delaware",
        "florida",
        "georgia",
        "hawaii",
        "idaho",
        "illinois",
        "indiana",
        "iowa",
        "kansas",
        "kentucky",
        "louisiana",
        "maine",
        "maryland",
        "massachusetts",
        "michigan",
        "minnesota",
        "mississippi",
        "missouri",
        "montana",
        "nebraska",
        "nevada",
        "new hampshire",
        "new jersey",
        "new mexico",
        "new york",
        "north carolina",
        "north dakota",
        "ohio",
        "oklahoma",
        "oregon",
        "pennsylvania",
        "rhode island",
        "south carolina",
        "south dakota",
        "tennessee",
        "texas",
        "utah",
        "vermont",
        "virginia",
        "washington",
        "west virginia",
        "wisconsin",
        "wyoming",
    )
    question_text = question.casefold()
    state = next(
        (name for name in states if re.search(rf"\b{re.escape(name)}\b", question_text)), None
    )
    if state is None:
        return None
    for source in sources:
        text = source.excerpt
        if not re.search(r"\bstate\s+stores\b", text, re.IGNORECASE):
            continue
        match = re.search(rf"\b{re.escape(state)}\s+(\d[\d,]*)\b", text, re.IGNORECASE)
        if match is None:
            continue
        if not _metric_scope_matches_question(question, text, f"{state} store count"):
            continue
        count = match.group(1)
        period = re.search(
            r"\b(?:as of|as at)\s+([A-Z][a-z]+\s+\d{1,2},?\s+\d{4})",
            text,
            re.IGNORECASE,
        )
        period_text = f" as of {period.group(1)}" if period else ""
        return AnswerResponse(
            answer=f"The report lists {count} stores in {state.title()}{period_text}.",
            found_evidence=True,
            sources=[source],
            method="deterministic state store-count table extraction",
        )
    return None


def _operated_and_licensed_store_summary_answer(
    question: str, sources: list[SourceExcerpt]
) -> AnswerResponse | None:
    """Extract total, operated, licensed, or regional store counts from a summary table."""
    if not re.search(r"\b(?:how many|number of|count of)\b", question, re.IGNORECASE):
        return None
    if not re.search(r"\bstores?\b", question, re.IGNORECASE):
        return None
    for source in sources:
        text = source.excerpt
        if (
            "company-operated stores" not in text.casefold()
            or "licensed stores" not in text.casefold()
        ):
            continue
        period = re.search(
            r"\bas of\s+([A-Z][a-z]+\s+\d{1,2},?\s+\d{4})",
            text,
            re.IGNORECASE,
        )
        period_text = f" as of {period.group(1)}" if period else ""
        if re.search(r"\bnorth america\b", question, re.IGNORECASE) and re.search(
            r"\binternational\b", question, re.IGNORECASE
        ):
            total = re.search(
                r"\btotal\s+([\d,]+)\s+100%\s+([\d,]+)\s+100%\s+([\d,]+)\s+100%",
                text,
                re.IGNORECASE,
            )
            if total:
                answer = (
                    f"{total.group(1)} stores in North America and "
                    f"{total.group(2)} stores in International{period_text}."
                )
            else:
                continue
        elif re.search(r"\bworldwide\b|\bglobal\b", question, re.IGNORECASE) and re.search(
            r"\blicensed\b", question, re.IGNORECASE
        ):
            total = re.search(
                r"\btotal\s+[\d,]+\s+100%\s+[\d,]+\s+100%\s+([\d,]+)\s+100%", text, re.IGNORECASE
            )
            company = re.search(
                r"\bcompany-operated stores\s+[\d,]+\s+\d+%\s+[\d,]+\s+\d+%\s+([\d,]+)\s+\d+%",
                text,
                re.IGNORECASE,
            )
            licensed = re.search(
                r"\blicensed stores\s+[\d,]+\s+\d+%\s+[\d,]+\s+\d+%\s+([\d,]+)\s+\d+%",
                text,
                re.IGNORECASE,
            )
            if total and company and licensed:
                answer = (
                    f"{total.group(1)} stores worldwide: "
                    f"{company.group(1)} company-operated and {licensed.group(1)} licensed"
                    f"{period_text}."
                )
            else:
                continue
        else:
            continue
        return AnswerResponse(
            answer=answer,
            found_evidence=True,
            sources=[source],
            method="deterministic operated/licensed store-count table extraction",
        )
    return None


def _average_ticket_table_answer(
    question: str, sources: list[SourceExcerpt]
) -> AnswerResponse | None:
    """Use the report's dollar-valued average-ticket row for retail basket questions."""
    question_text = question.casefold()
    if not re.search(
        r"\b(?:average\s+(?:customer\s+)?(?:basket|transaction|order)\s+"
        r"(?:value|amount)|average\s+ticket|spend\s+per\s+store\s+visit)\b",
        question_text,
    ):
        return None
    if re.search(r"\b(?:pro|professional|online|e-commerce|digital)\b", question_text):
        return None
    if re.search(r"\b(?:growth|increase|decrease|change|percentage)\b", question_text):
        return None
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    if not years:
        return None
    for source in sources:
        text = source.excerpt
        if "other metrics" not in text.casefold():
            continue
        match = re.search(r"\baverage ticket\s*\d*\s+", text, re.IGNORECASE)
        if match is None:
            continue
        columns = _table_fiscal_year_columns(text, match.start(), sources)
        if not columns or any(year not in columns for year in years):
            continue
        values = _numbers(text[match.end() : match.end() + 120])
        ordered_source_values = list(values)
        if len(ordered_source_values) < len(columns):
            continue
        # _numbers returns a set, so preserve the printed table order explicitly.
        ordered_source_values = [
            value.group(1).replace(",", "")
            for value in re.finditer(
                r"\$\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
                text[match.end() : match.end() + 120],
            )
        ]
        if len(ordered_source_values) < len(columns):
            continue
        by_year = dict(zip(columns, ordered_source_values, strict=False))
        ordered = [by_year[year] for year in years]
        if not _metric_scope_matches_question(
            question, text[match.start() : match.end() + 140], "average ticket"
        ):
            continue
        if len(years) == 1:
            answer = f"Average ticket was ${ordered[0]} in fiscal {years[0]}."
        else:
            answer = (
                f"Average ticket was ${ordered[0]} in fiscal {years[0]} "
                f"and ${ordered[1]} in fiscal {years[1]}."
            )
        return AnswerResponse(
            answer=answer,
            found_evidence=True,
            sources=[source],
            method="deterministic average-ticket table extraction",
        )
    return None


def _source_revenue_table_answer(
    question: str, sources: list[SourceExcerpt]
) -> AnswerResponse | None:
    """Extract products, services, and other revenue values from their table rows."""
    question_text = question.casefold()
    if (
        not re.search(r"\bproducts\b", question_text)
        or not re.search(r"\bservices\b", question_text)
        or not re.search(r"\bother\b", question_text)
    ):
        return None
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    if not years:
        return None
    for source in sources:
        text = source.excerpt
        marker = re.search(r"sources of revenue", text, re.IGNORECASE)
        if marker is None:
            continue
        end = re.search(r"the balances and classification", text[marker.end() :], re.IGNORECASE)
        block_end = marker.end() + end.start() if end else len(text)
        block = text[marker.start() : block_end]
        rows: dict[str, dict[str, str]] = {}
        for label in ("Products", "Services", "Other"):
            row = re.search(rf"\b{label}\b\s+", block, re.IGNORECASE)
            if row is None:
                rows = {}
                break
            full_row_start = marker.start() + row.start()
            columns = _table_fiscal_year_columns(text, full_row_start, sources)
            if not columns or any(year not in columns for year in years):
                rows = {}
                break
            values = [
                value.group(1).replace(",", "")
                for value in re.finditer(
                    r"\$?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
                    block[row.end() : row.end() + 120],
                )
            ][: len(columns)]
            if len(values) != len(columns):
                rows = {}
                break
            rows[label] = dict(zip(columns, values, strict=True))
        if len(rows) != 3:
            continue
        parts = [
            f"{label.lower()} revenue was ${_format_numeric_cell(rows[label][year])} million"
            for label in ("Products", "Services", "Other")
            for year in years[:1]
        ]
        if len(years) == 1:
            answer = f"In fiscal {years[0]}, " + ", ".join(parts) + "."
        else:
            answer = (
                "; ".join(
                    f"in fiscal {year}, "
                    + ", ".join(
                        f"{label.lower()} revenue was ${_format_numeric_cell(rows[label][year])} million"
                        for label in ("Products", "Services", "Other")
                    )
                    for year in years
                )
                + "."
            )
        return AnswerResponse(
            answer=answer,
            found_evidence=True,
            sources=[source],
            method="deterministic revenue-source table extraction",
        )
    return None


def _largest_merchandise_division_answer(
    question: str, sources: list[SourceExcerpt]
) -> AnswerResponse | None:
    """Compare division-level sales only within the requested fiscal-year column."""
    question_text = question.casefold()
    if not re.search(r"\b(?:highest|most|largest)\b", question_text) or not re.search(
        r"\bmerchandising?\s+division\b|\bdivision\b", question_text
    ):
        return None
    years = list(dict.fromkeys(re.findall(r"\b(?:19|20)\d{2}\b", question)))
    if not years:
        return None
    row_specs = (
        ("Home Décor", r"home\s+d[ée]cor\s*\d*\s+"),
        ("Building Products", r"building\s+products\s*\d*\s+"),
        ("Hardlines", r"hardlines\s*\d*\s+"),
        ("Other", r"\bother\s+"),
    )
    for source in sources:
        text = source.excerpt
        marker = re.search(r"net sales disaggregated by merchandise division", text, re.IGNORECASE)
        if marker is None:
            continue
        first_row = re.search(row_specs[0][1], text[marker.end() :], re.IGNORECASE)
        if first_row is None:
            continue
        block_start = marker.end() + first_row.start()
        block_text = text[block_start:]
        retail_total = re.search(r"\bretail home improvement\b", block_text, re.IGNORECASE)
        if retail_total:
            block_text = block_text[: retail_total.start()]
        columns = _table_fiscal_year_columns(text, block_start, sources)
        if not columns or any(year not in columns for year in years):
            continue
        period_index = columns.index(years[0])
        candidates: list[tuple[Decimal, str, str]] = []
        for label, pattern in row_specs:
            row = re.search(pattern, block_text, re.IGNORECASE)
            if row is None:
                continue
            values = [
                value.group(1).replace(",", "")
                for value in re.finditer(
                    r"\$?\s*((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)",
                    block_text[row.end() : row.end() + 200],
                )
            ]
            amount_index = period_index * 2
            if len(values) <= amount_index:
                continue
            candidates.append((Decimal(values[amount_index]), label, values[amount_index]))
        if not candidates:
            continue
        amount, label, formatted_amount = max(candidates)
        return AnswerResponse(
            answer=(
                f"{label} had the highest merchandise-division net sales in fiscal "
                f"{years[0]}, at ${_format_numeric_cell(formatted_amount)} million."
            ),
            found_evidence=True,
            sources=[source],
            method="deterministic merchandise-division table extraction",
        )
    return None
