import re
from decimal import Decimal

import pytest

from app.schemas.answers import AnswerResponse, FinancialFact, SourceExcerpt
from app.services.comparison import (
    _fact_from_structured,
    compare_report_values,
    find_same_company_conflicts,
    format_difference_summary,
)
from app.services.document_store import Document
from app.services.metric_matching import canonical_metric


def _table_answer(
    value: str,
    unit_context: str,
    label: str = "Net sales",
    period_kind: str | None = "flow",
    scope: str | None = "consolidated",
) -> AnswerResponse:
    currency = re.match(r"([$€£¥])", value)
    unit = (
        "percentage_points"
        if "%" in value
        else "billion"
        if "billion" in unit_context.casefold()
        else "million"
        if "million" in unit_context.casefold()
        else "thousand"
        if "thousand" in unit_context.casefold()
        else None
    )
    return AnswerResponse(
        answer="Net sales were reported from the cited table.",
        found_evidence=True,
        sources=[
            SourceExcerpt(
                page_number=1,
                excerpt=(
                    f"Reconstructed from the cited PDF table row: {label}; "
                    f"2025: {value}; table unit context: {unit_context}"
                ),
            )
        ],
        method="position-aware year-column table lookup",
        financial_facts=[
            FinancialFact(
                metric=canonical_metric(label) or label.casefold(),
                fiscal_year="2025",
                raw_value=value,
                unit=unit,
                currency_symbol=currency.group(1) if currency else None,
                is_percentage="%" in value,
                page_number=1,
                period_kind=period_kind,
                scope=scope,
            )
        ],
    )


def test_compute_difference_only_when_units_match() -> None:
    result = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        _table_answer("$ 100", "(in millions)"),
        "id-b",
        "report-b.pdf",
        _table_answer("$ 90", "(in millions)"),
    ).difference

    assert result is not None
    assert result.model_dump() == {
        "metric": "net revenue",
        "fiscal_year": "2025",
        "difference_value": "10",
        "unit": "million",
        "currency_symbol": "$",
        "direction": "first_higher",
        "higher_document_id": "id-a",
        "higher_filename": "report-a.pdf",
    }
    assert format_difference_summary(result) == (
        "Difference: report-a.pdf is higher by $10 million in fiscal 2025."
    )


def test_comparable_value_keeps_reported_value_and_normalized_value() -> None:
    fact = _table_answer("$ 1.2", "(in billions)").financial_facts[0]

    value = _fact_from_structured(fact)

    assert value is not None
    assert value.raw_value == "$ 1.2"
    assert value.numeric_value == Decimal("1.2")
    assert value.reported_scale == "billion"
    assert value.normalized_value == Decimal("1200.0")
    assert value.normalized_scale == "million"


def test_compute_difference_normalizes_billion_scale_to_millions() -> None:
    result = compare_report_values(
        "Compare revenue in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        _table_answer("$ 100", "(in billions)", "Revenue"),
        "id-b",
        "report-b.pdf",
        _table_answer("$ 90", "(in billions)", "Revenue"),
    ).difference

    assert result is not None
    assert result.difference_value == "10000"
    assert result.unit == "million"


def test_equivalent_billion_and_million_values_compare_as_equal() -> None:
    result = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        _table_answer("$ 1.2", "(in billions)"),
        "id-b",
        "report-b.pdf",
        _table_answer("$ 1,200", "(in millions)"),
    ).difference

    assert result is not None
    assert result.difference_value == "0"
    assert result.unit == "million"
    assert result.direction == "equal"


def test_same_company_conflicts_use_normalized_units_without_cross_currency_conflicts() -> None:
    first_document = Document(
        document_id="original",
        filename="original.pdf",
        pages=[],
        company_name="Alpha Inc.",
    )
    second_document = Document(
        document_id="amended",
        filename="amended.pdf",
        pages=[],
        company_name="Alpha, Incorporated",
    )
    equivalent_scales = find_same_company_conflicts(
        [
            (first_document, _table_answer("$ 1.2", "(in billions)")),
            (second_document, _table_answer("$ 1,200", "(in millions)")),
        ]
    )
    differing_values = find_same_company_conflicts(
        [
            (first_document, _table_answer("$ 1.2", "(in billions)")),
            (second_document, _table_answer("$ 1,250", "(in millions)")),
        ]
    )
    different_currencies = find_same_company_conflicts(
        [
            (first_document, _table_answer("$ 100", "(in millions)")),
            (second_document, _table_answer("€ 100", "(in millions)")),
        ]
    )

    assert equivalent_scales == []
    assert len(differing_values) == 1
    assert differing_values[0].values == ["$ 1.2 billion", "$ 1,250 million"]
    assert differing_values[0].unit is None
    assert different_currencies == []


def test_same_company_values_from_different_scopes_are_not_a_conflict() -> None:
    original = Document(
        document_id="original",
        filename="original.pdf",
        pages=[],
        company_name="Alpha Inc.",
    )
    segment = Document(
        document_id="segment",
        filename="segment.pdf",
        pages=[],
        company_name="Alpha, Incorporated",
    )

    conflicts = find_same_company_conflicts(
        [
            (original, _table_answer("$ 1,200", "(in millions)")),
            (
                segment,
                _table_answer("$ 100", "(in millions)", scope="United States segment"),
            ),
        ]
    )

    assert conflicts == []


def test_difference_uses_structured_facts_not_human_readable_citation_text() -> None:
    first = _table_answer("$ 100", "(in millions)").model_copy(
        update={"sources": [SourceExcerpt(page_number=1, excerpt="Reworded citation")]}
    )
    second = _table_answer("$ 90", "(in millions)").model_copy(
        update={"sources": [SourceExcerpt(page_number=1, excerpt="Another citation")]}
    )

    result = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        first,
        "id-b",
        "report-b.pdf",
        second,
    ).difference

    assert result is not None
    assert result.difference_value == "10"


def test_percentage_difference_is_reported_in_percentage_points() -> None:
    first = _table_answer("33.32%", "(in millions, except percentage data)")
    second = _table_answer("33.02%", "(in millions, except percentage data)")

    result = compare_report_values(
        "Compare net sales as a percentage in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        first,
        "id-b",
        "report-b.pdf",
        second,
    ).difference

    assert result is not None
    assert result.difference_value == "0.3"
    assert result.unit == "percentage_points"
    assert format_difference_summary(result) == (
        "Difference: report-a.pdf is higher by 0.3 percentage points in fiscal 2025."
    )


def test_alias_labels_can_compare_but_quarter_period_cannot_use_annual_facts() -> None:
    first = _table_answer("$ 100", "(in millions)", label="Net sales")
    second = _table_answer("$ 90", "(in millions)", label="Total net revenues")
    aliased = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        first,
        "id-b",
        "report-b.pdf",
        second,
    ).difference
    quarter_specific = compare_report_values(
        "Compare net sales for Q1 2025.",
        "id-a",
        "report-a.pdf",
        first,
        "id-b",
        "report-b.pdf",
        first,
    ).difference

    assert aliased is not None
    assert aliased.metric == "net revenue"
    assert quarter_specific is None


def test_period_flow_and_point_in_time_values_are_not_compared() -> None:
    result = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        _table_answer("$ 100", "(in millions)", period_kind="flow"),
        "id-b",
        "report-b.pdf",
        _table_answer("$ 90", "(in millions)", period_kind="point_in_time"),
    ).difference

    assert result is None


def test_comparison_requires_matching_explicit_scope_and_period_kind() -> None:
    different_scope = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        _table_answer("$ 100", "(in millions)", scope="United States segment"),
        "id-b",
        "report-b.pdf",
        _table_answer("$ 90", "(in millions)"),
    ).difference
    unknown_period = compare_report_values(
        "Compare special KPI in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        _table_answer("$ 100", "(in millions)", label="Special KPI", period_kind="flow"),
        "id-b",
        "report-b.pdf",
        _table_answer("$ 90", "(in millions)", label="Special KPI", period_kind=None),
    ).difference

    assert different_scope is None
    assert unknown_period is None


def test_comparison_requires_the_fact_page_and_report_to_match_its_citation() -> None:
    uncited_fact = _table_answer("$ 100", "(in millions)").model_copy(
        update={"sources": [SourceExcerpt(page_number=2, excerpt="Other page")]}
    )
    misattributed_fact = _table_answer("$ 100", "(in millions)").model_copy(
        update={
            "sources": [
                SourceExcerpt(
                    page_number=1,
                    excerpt="Other report",
                    document_id="wrong-report",
                )
            ]
        }
    )

    assert (
        compare_report_values(
            "Compare net sales in fiscal 2025.",
            "id-a",
            "report-a.pdf",
            uncited_fact,
            "id-b",
            "report-b.pdf",
            _table_answer("$ 90", "(in millions)"),
        ).difference
        is None
    )
    assert (
        compare_report_values(
            "Compare net sales in fiscal 2025.",
            "id-a",
            "report-a.pdf",
            misattributed_fact,
            "id-b",
            "report-b.pdf",
            _table_answer("$ 90", "(in millions)"),
        ).difference
        is None
    )


def test_comparison_decision_explains_common_blockers() -> None:
    base = _table_answer("$ 100", "(in millions)")
    cases = [
        (
            "Compare net sales in fiscal 2025.",
            base.model_copy(update={"found_evidence": False}),
            base,
            "missing_evidence",
        ),
        (
            "Compare net sales for Q1 2025.",
            base,
            base,
            "unsupported_period",
        ),
        (
            "Compare net sales in fiscal 2025.",
            base.model_copy(update={"method": "BM25 retrieval"}),
            base,
            "unsupported_answer",
        ),
        (
            "Compare net sales in fiscal 2025.",
            base.model_copy(update={"financial_facts": []}),
            base,
            "missing_value",
        ),
        (
            "Compare net sales in fiscal 2025.",
            base.model_copy(
                update={
                    "sources": [
                        SourceExcerpt(
                            page_number=1,
                            excerpt="Other report",
                            document_id="wrong-report",
                        )
                    ]
                }
            ),
            base,
            "source_attribution",
        ),
        (
            "Compare net sales in fiscal 2025.",
            base.model_copy(
                update={
                    "financial_facts": [
                        base.financial_facts[0],
                        base.financial_facts[0].model_copy(update={"raw_value": "$ 101"}),
                    ]
                }
            ),
            base,
            "ambiguous_value",
        ),
        (
            "Compare net sales in fiscal 2025.",
            base.model_copy(
                update={
                    "financial_facts": [
                        base.financial_facts[0].model_copy(update={"raw_value": "$ invalid"})
                    ]
                }
            ),
            base,
            "unparseable_value",
        ),
        (
            "Compare net sales in fiscal 2025.",
            base,
            _table_answer("€ 100", "(in millions)"),
            "currency_mismatch",
        ),
        (
            "Compare net sales in fiscal 2025.",
            base,
            _table_answer("$ 100", "(in millions)", "Operating expenses"),
            "metric_mismatch",
        ),
        (
            "Compare net sales in fiscal 2025.",
            base,
            _table_answer("$ 100", "(in millions)", scope="United States segment"),
            "scope_mismatch",
        ),
    ]

    for question, first, second, expected_reason in cases:
        decision = compare_report_values(
            question, "id-a", "report-a.pdf", first, "id-b", "report-b.pdf", second
        )
        blocker = decision.blocker("id-a", "report-a.pdf", "id-b", "report-b.pdf")

        assert decision.difference is None
        assert blocker is not None
        assert blocker.reason == expected_reason
        assert blocker.filenames == ["report-a.pdf", "report-b.pdf"]
        assert blocker.message


def test_comparison_decision_reports_period_and_value_type_mismatches() -> None:
    amount = _table_answer("$ 100", "(in millions)")
    unknown_metric_fact = amount.financial_facts[0].model_copy(
        update={"metric": "special kpi", "period_kind": None}
    )
    known_metric_fact = amount.financial_facts[0].model_copy(
        update={"metric": "special kpi", "period_kind": "flow"}
    )
    period_mismatch = compare_report_values(
        "Compare special KPI in fiscal 2025.",
        "id-a",
        "a.pdf",
        amount.model_copy(update={"financial_facts": [unknown_metric_fact]}),
        "id-b",
        "b.pdf",
        amount.model_copy(update={"financial_facts": [known_metric_fact]}),
    )
    value_type_mismatch = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "a.pdf",
        amount,
        "id-b",
        "b.pdf",
        _table_answer("10%", "(percentage)").model_copy(
            update={
                "financial_facts": [
                    FinancialFact(
                        metric="net revenue",
                        fiscal_year="2025",
                        raw_value="10%",
                        is_percentage=True,
                        page_number=1,
                        period_kind="flow",
                    )
                ]
            }
        ),
    )

    assert period_mismatch.reason == "period_mismatch"
    assert value_type_mismatch.reason == "value_type_mismatch"


def test_normalizes_different_scales_and_rejects_currency_or_model_mismatch() -> None:
    different_scales = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        _table_answer("$ 100", "(in millions)"),
        "id-b",
        "report-b.pdf",
        _table_answer("$ 90", "(in thousands)"),
    ).difference
    model_answer = _table_answer("$ 90", "(in millions)").model_copy(
        update={"method": "BM25 retrieval + local model"}
    )
    non_deterministic = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        _table_answer("$ 100", "(in millions)"),
        "id-b",
        "report-b.pdf",
        model_answer,
    ).difference

    assert different_scales is not None
    assert different_scales.difference_value == "99.91"
    assert different_scales.unit == "million"

    different_currencies = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "id-a",
        "report-a.pdf",
        _table_answer("$ 100", "(in millions)"),
        "id-b",
        "report-b.pdf",
        _table_answer("€ 90", "(in millions)"),
    ).difference
    assert non_deterministic is None
    assert different_currencies is None


def test_two_unscoped_figures_cannot_establish_a_difference_or_conflict() -> None:
    a = _table_answer("$ 123", "(in millions)", scope=None)
    b = _table_answer("$ 100", "(in millions)", scope=None)
    pair = compare_report_values("Compare revenue for 2025", "a", "a.pdf", a, "b", "b.pdf", b)
    assert pair.reason == "scope_mismatch"
    assert pair.difference is None
    reports = [
        (Document(document_id=i, filename=i, pages=[], company_name="Acme"), answer)
        for i, answer in [("a", a), ("b", b)]
    ]
    assert find_same_company_conflicts(reports) == []


@pytest.mark.parametrize(
    ("raw", "context"),
    [
        ("—", "in millions"),
        ("100", "in millions"),
        ("$ 100", "no scale"),
        ("$ NaN", "in millions"),
        ("$ Infinity", "in millions"),
    ],
)
def test_incomplete_or_nonfinite_second_value_blocks_arithmetic(raw: str, context: str) -> None:
    result = compare_report_values(
        "Compare net sales in fiscal 2025.",
        "first",
        "first.pdf",
        _table_answer("$ 100", "in millions"),
        "second",
        "second.pdf",
        _table_answer(raw, context),
    )
    assert result.difference is None
    assert result.reason == "unparseable_value"


def test_parenthesized_losses_are_negative_across_scales() -> None:
    result = compare_report_values(
        "Compare operating income in fiscal 2025.",
        "first",
        "first.pdf",
        _table_answer("$ (2)", "in millions", "Operating income"),
        "second",
        "second.pdf",
        _table_answer("$ (500)", "in thousands", "Operating income"),
    )
    assert result.blocker("first", "first.pdf", "second", "second.pdf") is None
    assert result.difference is not None
    assert result.difference.direction == "second_higher"
    assert result.difference.difference_value == "1.5"
