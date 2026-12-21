"""Recover simple year/value tables from positioned PDF text fragments.

This module intentionally stops at table structure. It does not decide whether a
row answers a question, convert units, or generate a financial conclusion.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from typing import Any, Literal

PeriodKind = Literal["flow", "point_in_time"]

YEAR_RE = re.compile(r"((?:19|20)\d{2})(?:\s*\([a-z]\))?", re.IGNORECASE)
DATE_HEADER_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)"
    r"\s+\d{1,2},\s*((?:19|20)\d{2})\b",
    re.IGNORECASE,
)
STATEMENT_TITLE_RE = re.compile(
    r"^(?:(?:consolidated|condensed)\s+){0,2}(?:"
    r"statements?\s+of\s+(?:operations|income|earnings|cash\s+flows)|"
    r"income\s+statements?|balance\s+sheets?|"
    r"statements?\s+of\s+financial\s+position)"
    r"(?:\s*\([^)]*\))?(?:\s+(?:for|at|as\s+of)\b.*)?$",
    re.IGNORECASE,
)
NUMBER_RE = re.compile(
    r"(?<![A-Za-z])(?:\$\s*)?(?:"
    r"(?<!\S)[—–](?=\s*(?:\(|\$|\d|[—–]|$))|"
    r"\(\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*\)|"
    r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
    r")(?:\s*%)?(?![A-Za-z])"
)
ROW_Y_TOLERANCE = 1.5
CONTINUATION_Y_TOLERANCE = 12.5
NON_METRIC_START_RE = re.compile(
    r"^(?:the following|following|in|for|as|on|by|from|during|our|we|there|"
    r"these|this|that|and|or|but|according|additionally)\b",
    re.IGNORECASE,
)
TRAILING_FRAGMENT_RE = re.compile(r"\b(?:of|for|to|in|by|from|with|as)\s*$", re.IGNORECASE)


@dataclass(frozen=True)
class PositionedText:
    """A selectable-text fragment and its PDF-page origin in points."""

    x: float
    y: float
    text: str


@dataclass(frozen=True)
class FinancialTableRow:
    """One labeled row, with raw printed cell text keyed by year."""

    label: str
    values_by_year: dict[str, str]
    percentages_by_year: dict[str, str] | None = None
    section: str | None = None


@dataclass(frozen=True)
class PositionedYearTable:
    """A simple year-column table reconstructed from one PDF page."""

    page_number: int
    years: tuple[str, ...]
    rows: tuple[FinancialTableRow, ...]
    unit_context: str | None = None
    period_kind: PeriodKind | None = None
    scope: str | None = None

    def get_row(self, label: str) -> FinancialTableRow | None:
        """Return a row by exact normalized label, ignoring case and spacing."""
        target = _normalize_label(label)
        return next(
            (row for row in self.rows if _normalize_label(row.label) == target),
            None,
        )


def infer_statement_period_kind(text: str) -> PeriodKind | None:
    """Classify a recognized statement heading without guessing from row labels."""
    for line in text.splitlines():
        title = " ".join(line.split())
        if not STATEMENT_TITLE_RE.fullmatch(title):
            continue
        if re.search(r"\bbalance sheets?\b|\bfinancial position\b", title, re.I):
            return "point_in_time"
        if re.search(r"\b(?:operations|income|earnings|cash flows)\b", title, re.I):
            return "flow"
    return None


def _heading_scope(text: str) -> str | None:
    lines = [" ".join(line.lower().split()) for line in text.splitlines()]
    titles = [line for line in lines if STATEMENT_TITLE_RE.fullmatch(line)]
    segments = [
        line
        for line in lines
        if re.fullmatch(r"(?:segment|business unit)\s*:\s*[\w &.-]{1,60}", line)
    ]
    if len(segments) == 1 and not titles:
        return segments[0]
    if (
        len(titles) == 1
        and "consolidated" in titles[0].split()
        and not re.search(r"\b(?:segments?|business units?)\b", text, re.I)
    ):
        return "consolidated"
    return None


def annotate_statement_period_kind(
    tables: tuple[PositionedYearTable, ...], text: str
) -> tuple[PositionedYearTable, ...]:
    """Attach period meaning to parsed tables only when a clear heading exists."""
    period_kind = infer_statement_period_kind(text)
    scope = _heading_scope(text) if len(tables) == 1 else None
    return tuple(
        replace(table, period_kind=table.period_kind or period_kind, scope=table.scope or scope)
        for table in tables
    )


def _normalize_label(label: str) -> str:
    """Normalize whitespace artifacts in extracted labels without fuzzy matching."""
    collapsed = " ".join(label.split())
    # Text extraction can preserve the dot leaders used to align statement
    # labels with their numeric columns.
    collapsed = re.sub(r"\s*\.{2,}\s*$", "", collapsed)
    # Some PDF fonts insert a gap inside an initial capitalized word (e.g.
    # ``T otal``). Joining a single capital to its following lowercase token
    # repairs this extraction artifact while keeping actual row text intact.
    collapsed = re.sub(r"\b([A-Z])\s+([a-z]{2,})\b", r"\1\2", collapsed)
    return collapsed.casefold()


def _is_financial_row_label(label: str, values: dict[str, str], years: tuple[str, ...]) -> bool:
    """Reject obvious prose fragments and header years misread as financial cells."""
    label = " ".join(label.split())
    if (
        not label
        or len(label) > 110
        or len(label.split()) > 16
        or re.search(r"[!?;]|(?<=[a-z0-9])\.(?:\s|$)", label)
        or NUMBER_RE.search(label)
        or YEAR_RE.search(label)
        or NON_METRIC_START_RE.search(label)
        or TRAILING_FRAGMENT_RE.search(label)
    ):
        return False
    return not any(values.get(year, "").strip() == year for year in years)


def extract_positioned_text(page: Any) -> tuple[PositionedText, ...]:
    """Use pypdf's visitor callback to retain fragment positions on a page."""
    fragments: list[PositionedText] = []

    def collect(text: str, _cm: Any, tm: Any, _font: Any, _font_size: Any) -> None:
        cleaned = " ".join(text.split())
        if cleaned:
            fragments.append(PositionedText(x=float(tm[4]), y=float(tm[5]), text=cleaned))

    page.extract_text(visitor_text=collect)
    return tuple(fragments)


def _year_header_candidates(
    fragments: tuple[PositionedText, ...] | list[PositionedText],
) -> list[tuple[float, list[tuple[str, float]]]]:
    candidates: list[tuple[float, list[tuple[str, float]]]] = []
    year_fragments: list[tuple[float, re.Match[str], PositionedText]] = []
    for fragment in fragments:
        year_match = YEAR_RE.fullmatch(fragment.text.strip())
        if year_match is not None:
            year_fragments.append((fragment.y, year_match, fragment))
            continue
        # Some annual reports print full period-end dates in a single header
        # fragment instead of standalone year cells.
        for date_match in DATE_HEADER_RE.finditer(fragment.text):
            year_fragments.append((fragment.y, date_match, fragment))

    for y, _, _ in sorted(year_fragments, key=lambda item: -item[0]):
        if any(abs(y - baseline) <= ROW_Y_TOLERANCE for baseline, _ in candidates):
            continue
        same_line = [
            (match.group(1), fragment.x)
            for fragment_y, match, fragment in year_fragments
            if abs(fragment_y - y) <= ROW_Y_TOLERANCE
        ]
        unique_years: dict[str, float] = {}
        for year, x in sorted(same_line, key=lambda item: item[1]):
            unique_years.setdefault(year, x)
        if len(unique_years) >= 2:
            candidates.append((y, list(unique_years.items())))
    return candidates


def parse_positioned_year_tables(
    page_number: int,
    fragments: tuple[PositionedText, ...] | list[PositionedText],
) -> tuple[PositionedYearTable, ...]:
    """Parse independent year tables found on one PDF page."""
    candidates = _year_header_candidates(fragments)
    candidates.sort(key=lambda item: -item[0])
    tables = []
    for index, (header_y, _) in enumerate(candidates):
        next_header_y = candidates[index + 1][0] if index + 1 < len(candidates) else None
        table = _parse_positioned_year_table(
            page_number,
            fragments,
            header_y_hint=header_y,
            next_header_y=next_header_y,
        )
        if table is not None:
            upper = candidates[index - 1][0] if index else float("inf")
            heading = "\n".join(
                f.text for f in fragments if header_y < f.y < upper and f.y - header_y <= 100
            )
            scope = _heading_scope(heading)
            if scope == "consolidated":
                body = " ".join(
                    f.text
                    for f in fragments
                    if f.y <= header_y and (next_header_y is None or f.y > next_header_y)
                )
                if re.search(r"\b(?:segments?|business units?)\b", body, re.I):
                    scope = None
            tables.append(replace(table, scope=scope))
    return tuple(tables)


def parse_statement_text_table(page_number: int, text: str) -> PositionedYearTable | None:
    """Fallback for simple income, balance-sheet, and cash-flow statements.

    This intentionally runs only on recognized income, balance-sheet, and
    cash-flow statement pages. It preserves year order and unit headings and
    does not attempt arbitrary page-wide table detection.
    """
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    statement_index = next(
        (index for index, line in enumerate(lines) if STATEMENT_TITLE_RE.fullmatch(line)),
        None,
    )
    # Some issuers put each year-end date on a separate line, while others
    # include all year labels on one header line. Prefer a recognizable
    # statement heading; if text extraction puts the heading after the table,
    # accept a conventional "For the year ended" header with an explicit unit.
    header_index = None
    years: list[str] = []
    title_has_year = statement_index is not None and YEAR_RE.search(lines[statement_index])
    header_start = (
        (statement_index if title_has_year else statement_index + 1)
        if statement_index is not None
        else 0
    )
    header_end = min(len(lines), header_start + 18)
    header_candidates = range(header_start, header_end)
    for index in header_candidates:
        window = lines[index : index + 8]
        window_text = " ".join(window)
        if statement_index is None and not re.search(r"\bfor the year ended\b", window_text, re.I):
            continue
        if statement_index is None and not any(
            re.search(r"\bin\s+(?:millions?|thousands?|billions?)\b", line, re.I)
            for line in lines[max(0, index - 4) : index + 1]
        ):
            continue
        matches = re.findall(r"\b(?:19|20)\d{2}\b", window_text)
        distinct_years = list(dict.fromkeys(matches))
        if len(distinct_years) >= 2:
            years = distinct_years
            # The actual data starts after the last line in this date/header
            # cluster, before the first recognizable numeric statement row.
            header_index = index
            for later in range(index + 1, min(index + 9, len(lines))):
                if (
                    re.search(
                        r"\b(?:revenues?|sales|income|expenses?|costs?)\b", lines[later], re.I
                    )
                    and len(re.findall(r"\d[\d,]*(?:\.\d+)?", lines[later])) >= 2
                ):
                    header_index = later - 1
                    break
            break
    if header_index is None:
        return None

    unit_context = next(
        (
            line
            for line in lines[max(0, header_start - 4) : header_index + 1]
            if re.search(r"\bin\s+(?:millions?|thousands?|billions?)\b", line, re.I)
        ),
        None,
    )
    if unit_context:
        unit_context = re.sub(r"\s+(?:19|20)\d{2}\b.*$", "", unit_context).strip()
    rows = []
    current_section: str | None = None
    cell_pattern = re.compile(
        r"(?<![A-Za-z])(?:\$\s*)?(?:\(\s*(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?\s*\)|"
        r"\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:\s*%)?"
    )
    for line in lines[header_index + 1 :]:
        if re.match(r"See accompanying notes", line, re.I):
            break
        if re.search(
            r"\b(?:basic|diluted)\s+earnings\b.*\bper\s+(?:common\s+)?share\b",
            line,
            re.IGNORECASE,
        ):
            current_section = "per_share"
        matches = list(cell_pattern.finditer(line))
        if len(matches) < len(years):
            continue
        cells = matches[-len(years) :]
        label = line[: cells[0].start()].strip(" :\t")
        label = re.sub(r"\s+\([0-9]+\)\s*$", "", label)
        label = re.sub(r"\s+[A-Z](?:\s+[A-Z])?\s*$", "", label)
        label = label.strip(" :\t")
        if not label or not re.search(r"[A-Za-z]", label) or len(label) > 110:
            continue
        values = [match.group(0).strip() for match in cells]
        rows.append(
            FinancialTableRow(
                label=label,
                values_by_year=dict(zip(years, values, strict=True)),
                section=current_section,
            )
        )
    rows = [
        row for row in rows if _is_financial_row_label(row.label, row.values_by_year, tuple(years))
    ]
    if not rows:
        return None
    return PositionedYearTable(
        page_number=page_number,
        years=tuple(years),
        rows=tuple(rows),
        unit_context=unit_context,
        period_kind=infer_statement_period_kind(text),
    )


def parse_reported_gross_margin_percentage(
    page_number: int, text: str
) -> PositionedYearTable | None:
    """Recover annual gross-margin percentages from compact MD&A summaries.

    Some filings put quarterly and annual results in one text table, which the
    year-column parser intentionally rejects as ambiguous. When the report
    labels a gross-margin-percentage row and has a distinct annual header, use
    the last two reported percentages as the annual values.
    """
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    for index, line in enumerate(lines):
        if not re.match(r"gross margin percentage\b", line, re.IGNORECASE):
            continue
        header = " ".join(lines[max(0, index - 20) : index])
        if not re.search(r"\byears ended\b", header, re.IGNORECASE):
            continue
        years = list(dict.fromkeys(YEAR_RE.findall(header)))[-2:]
        percentages = re.findall(r"\(?\d[\d,]*(?:\.\d+)?\)?\s*%", line)
        if len(years) != 2 or len(percentages) < 2:
            continue
        return PositionedYearTable(
            page_number=page_number,
            years=tuple(years),
            rows=(
                FinancialTableRow(
                    label="Gross margin percentage",
                    values_by_year=dict(zip(years, percentages[-2:], strict=True)),
                ),
            ),
        )
    return None


def merge_statement_text_table(
    positioned_tables: tuple[PositionedYearTable, ...],
    statement_table: PositionedYearTable,
) -> tuple[PositionedYearTable, ...]:
    """Fill missing rows/unit context from reading-order statement extraction."""
    for index, table in enumerate(positioned_tables):
        if table.years != statement_table.years:
            continue
        existing_labels = {_normalize_label(row.label) for row in table.rows}
        statement_labels = {_normalize_label(row.label) for row in statement_table.rows}
        if not existing_labels.intersection(statement_labels):
            continue
        merged_rows = (
            *table.rows,
            *(
                row
                for row in statement_table.rows
                if _normalize_label(row.label) not in existing_labels
            ),
        )
        merged = PositionedYearTable(
            page_number=table.page_number,
            years=table.years,
            rows=merged_rows,
            scope=table.scope,
            unit_context=table.unit_context or statement_table.unit_context,
            period_kind=table.period_kind or statement_table.period_kind,
        )
        return (*positioned_tables[:index], merged, *positioned_tables[index + 1 :])

    return (*positioned_tables, statement_table)


def parse_positioned_year_table(
    page_number: int, fragments: tuple[PositionedText, ...] | list[PositionedText]
) -> PositionedYearTable | None:
    """Parse the first year table on a page for backwards compatibility."""
    tables = parse_positioned_year_tables(page_number, fragments)
    return tables[0] if tables else None


def _parse_positioned_year_table(
    page_number: int,
    fragments: tuple[PositionedText, ...] | list[PositionedText],
    *,
    header_y_hint: float,
    next_header_y: float | None,
) -> PositionedYearTable | None:
    """Reconstruct the first clear table with at least two year columns.

    Columns are identified by year-header x positions. Text fragments are
    grouped by their vertical baseline; separate numeric fragments are assigned
    by x position, while a row rendered as one left-to-right fragment is mapped
    by its printed cell order when the header identifies any extra change
    column. Ambiguous/incomplete rows are skipped rather than guessed.
    """
    candidates = _year_header_candidates(fragments)
    if not candidates:
        return None

    header_y, year_columns = min(
        candidates,
        key=lambda item: abs(item[0] - header_y_hint),
    )
    if abs(header_y - header_y_hint) > ROW_Y_TOLERANCE:
        return None
    year_columns.sort(key=lambda item: item[1])
    years = tuple(year for year, _ in year_columns)
    first_year_x = year_columns[0][1]
    last_year_x = year_columns[-1][1]
    header_fragments = [
        fragment for fragment in fragments if abs(fragment.y - header_y) <= ROW_Y_TOLERANCE
    ]
    trailing_column_titles = {
        "change",
        "% change",
        "change %",
        "growth",
        "% growth",
        "variance",
    }
    trailing_columns = [
        fragment
        for fragment in header_fragments
        if fragment.x > last_year_x
        and " ".join(fragment.text.casefold().split()) in trailing_column_titles
    ]
    inline_value_stride = 1
    has_inline_percentages = False
    for fragment in fragments:
        if 0 < header_y - fragment.y <= 30:
            amount_percentage_groups = re.findall(
                r"Amount\s+%\s*Sales", fragment.text, re.IGNORECASE
            )
            if len(amount_percentage_groups) == len(years):
                # Lowe's earnings statement prints an amount and a % of sales
                # for each period. Keep the amount column for each year; the
                # percentage is a separate measure and must not be mistaken
                # for the next year's amount.
                inline_value_stride = 2
                has_inline_percentages = True
    expected_data_columns = len(years) * inline_value_stride + len(trailing_columns)

    lines: list[tuple[float, list[PositionedText]]] = []
    for fragment in sorted(fragments, key=lambda item: (-item.y, item.x)):
        if abs(fragment.y - header_y) <= ROW_Y_TOLERANCE:
            continue
        if fragment.y >= header_y or (next_header_y is not None and fragment.y <= next_header_y):
            continue
        line = next(
            (line for line in lines if abs(line[0] - fragment.y) <= ROW_Y_TOLERANCE),
            None,
        )
        if line is None:
            lines.append((fragment.y, [fragment]))
        else:
            line[1].append(fragment)

    rows: list[FinancialTableRow] = []
    last_row_y: float | None = None
    table_body_started = False
    current_section: str | None = None
    pending_label: str | None = None
    pending_label_y: float | None = None
    for y, line_fragments in sorted(lines, key=lambda item: -item[0]):
        labels: list[PositionedText] = []
        cell_fragments: list[tuple[float, str]] = []
        inline_values: list[str] = []
        inline_percentages: list[str] = []
        for fragment in line_fragments:
            matches = list(NUMBER_RE.finditer(fragment.text))
            if fragment.x < first_year_x - 35:
                if not matches:
                    labels.append(fragment)
                    continue
                prefix = fragment.text[: matches[0].start()].strip()
                if prefix:
                    labels.append(PositionedText(x=fragment.x, y=fragment.y, text=prefix))
                trailing_text = fragment.text[matches[-1].end() :].strip() if matches else ""
                trailing_text_is_marker = (
                    not trailing_text
                    or re.fullmatch(r"[.,;:()†‡*\d\s]+", trailing_text) is not None
                )
                if len(matches) == expected_data_columns and trailing_text_is_marker:
                    inline_values = [
                        matches[index * inline_value_stride].group(0).strip()
                        for index in range(len(years))
                    ]
                    if has_inline_percentages:
                        inline_percentages = [
                            (
                                matches[index * inline_value_stride + 1].group(0).strip()
                                if "%" in matches[index * inline_value_stride + 1].group(0)
                                or matches[index * inline_value_stride + 1].group(0).strip()
                                in {"—", "–"}
                                else matches[index * inline_value_stride + 1].group(0).strip() + "%"
                            )
                            for index in range(len(years))
                        ]
                continue
            if len(matches) != 1:
                continue
            if YEAR_RE.fullmatch(fragment.text.strip()):
                continue
            cell_fragments.append((fragment.x, matches[0].group(0).strip()))

        current_label = " ".join(
            fragment.text for fragment in sorted(labels, key=lambda item: item.x)
        )
        if pending_label is not None:
            if (
                labels
                and current_label[:1].islower()
                and pending_label_y is not None
                and 0 < pending_label_y - y <= CONTINUATION_Y_TOLERANCE
            ):
                labels.insert(
                    0,
                    PositionedText(
                        x=min(fragment.x for fragment in labels),
                        y=pending_label_y,
                        text=pending_label,
                    ),
                )
                current_label = " ".join(
                    fragment.text for fragment in sorted(labels, key=lambda item: item.x)
                )
                pending_label = None
                pending_label_y = None
            elif inline_values or cell_fragments:
                # A capitalized new row starts a fresh metric, so an earlier
                # label-only line was likely a section heading.
                pending_label = None
                pending_label_y = None

        if (
            table_body_started
            and labels
            and not inline_values
            and any(
                NUMBER_RE.search(fragment.text)
                for fragment in line_fragments
                if fragment.x < first_year_x - 35
            )
        ):
            # The table's first prose paragraph often follows its final row.
            # Stop there rather than treating prose amounts as another row.
            break

        if (
            labels
            and not inline_values
            and not cell_fragments
            and re.search(
                r"\b(?:basic|diluted)\s+earnings\b.*\bper\s+(?:common\s+)?share\b",
                current_label,
                re.IGNORECASE,
            )
        ):
            current_section = "per_share"

        if inline_values and labels and not cell_fragments:
            label = " ".join(fragment.text for fragment in sorted(labels, key=lambda item: item.x))
            rows.append(
                FinancialTableRow(
                    label=label,
                    values_by_year=dict(zip(years, inline_values, strict=True)),
                    percentages_by_year=(
                        dict(zip(years, inline_percentages, strict=True))
                        if inline_percentages
                        else None
                    ),
                    section=current_section,
                )
            )
            last_row_y = y
            table_body_started = True
            continue

        if cell_fragments and labels:
            values: dict[str, str] = {}
            ambiguous = False
            for x, raw_value in cell_fragments:
                year, _ = min(year_columns, key=lambda item: abs(item[1] - x))
                if year in values:
                    ambiguous = True
                    break
                values[year] = raw_value
            label = " ".join(fragment.text for fragment in sorted(labels, key=lambda item: item.x))
            if not ambiguous and len(values) == len(years) and label:
                ordered_values = {year: values[year] for year in years}
                rows.append(
                    FinancialTableRow(
                        label=label,
                        values_by_year=ordered_values,
                        section=current_section,
                    )
                )
                last_row_y = y
                table_body_started = True
            continue

        # Wrapped row labels sometimes continue on the next baseline without
        # numeric cells. Attach only lowercase continuation text close to the
        # previous data row; section headings are left separate/ignored.
        continuation = " ".join(
            fragment.text for fragment in sorted(labels, key=lambda item: item.x)
        )
        if (
            labels
            and not cell_fragments
            and rows
            and last_row_y is not None
            and 0 < last_row_y - y <= CONTINUATION_Y_TOLERANCE
            and continuation[:1].islower()
        ):
            previous = rows[-1]
            rows[-1] = FinancialTableRow(
                label=f"{previous.label} {continuation}",
                values_by_year=previous.values_by_year,
                percentages_by_year=previous.percentages_by_year,
                section=previous.section,
            )
        elif labels and not inline_values and not cell_fragments:
            pending_label = continuation
            pending_label_y = y

    rows = [row for row in rows if _is_financial_row_label(row.label, row.values_by_year, years)]
    if not rows:
        return None

    unit_fragment = min(
        (
            fragment
            for fragment in fragments
            if abs(fragment.y - header_y) <= 100
            and (next_header_y is None or fragment.y > next_header_y)
            if re.search(
                r"\bin\s+(?:millions?|thousands?|billions?)\b",
                fragment.text,
                re.IGNORECASE,
            )
        ),
        key=lambda fragment: abs(fragment.y - header_y),
        default=None,
    )
    unit_context = unit_fragment.text if unit_fragment else None
    return PositionedYearTable(
        page_number=page_number,
        years=years,
        rows=tuple(rows),
        unit_context=unit_context,
    )
