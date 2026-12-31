"""Project supported financial cells into a traceable common vocabulary."""

from collections.abc import Iterator

from app.schemas.answers import StructuredFinancialFact
from app.services.document_store import Document
from app.services.financial_table_parser import PositionedYearTable
from app.services.metric_matching import canonical_metric, period_kind_for_metric


def extract_structured_financial_facts(
    document: Document,
) -> list[StructuredFinancialFact]:
    """Derive facts from stored tables without discarding their reported labels."""
    facts: list[StructuredFinancialFact] = []
    for page in document.pages:
        for table_index, table in enumerate(page.year_tables, start=1):
            facts.extend(_table_facts(table, table_index))
    return facts


def _table_facts(table: PositionedYearTable, table_index: int) -> Iterator[StructuredFinancialFact]:
    for row_index, row in enumerate(table.rows, start=1):
        metric = canonical_metric(row.label, section=row.section)
        if metric is None:
            continue
        cells = (("amount", row.values_by_year), ("percentage", row.percentages_by_year or {}))
        for period_label in table.years:
            for value_type, values in cells:
                value = values.get(period_label)
                if value:
                    yield StructuredFinancialFact(
                        metric=metric,
                        reported_label=row.label,
                        period_label=period_label,
                        raw_value=value,
                        value_type=value_type,
                        page_number=table.page_number,
                        table_index=table_index,
                        row_index=row_index,
                        unit_context=table.unit_context,
                        scope=table.scope,
                        period_kind=table.period_kind or period_kind_for_metric(metric),
                    )
