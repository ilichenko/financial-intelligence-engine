from app.services.metric_matching import canonical_metric, metric_matches_question


def test_per_share_section_cannot_be_classified_as_net_income() -> None:
    assert canonical_metric("Net income", section="per_share") is None
    assert canonical_metric("Net income") == "net income"
    assert (
        canonical_metric("Diluted earnings per share", section="per_share")
        == "diluted earnings per share"
    )


def test_common_financial_statement_aliases_match() -> None:
    assert canonical_metric("Cost of revenues") == "cost of sales"
    assert metric_matches_question("What were cost of revenue in 2025?", "Cost of sales")
    assert canonical_metric("Research and development expenses") == "research and development"
    assert metric_matches_question("How much did R&D cost?", "Research and development")
    assert canonical_metric("Income from operations") == "operating income"
    assert canonical_metric("Net cash provided by operating activities") == "operating cash flow"


def test_common_annual_report_row_wording_matches_the_requested_metric() -> None:
    assert metric_matches_question(
        "What was diluted earnings per share in fiscal 2025?",
        "Diluted earnings per common share",
    )
    assert metric_matches_question(
        "What were net earnings attributable to Starbucks?",
        "Net earnings attributable to Starbucks",
    )
    assert metric_matches_question(
        "How much cash did Starbucks pay in dividends?",
        "Cash dividends paid",
    )
    assert metric_matches_question(
        "What was operating income margin as a percentage of sales?",
        "Operating income margin",
    )
    assert metric_matches_question(
        "What was short-term investments?",
        "Less: Short-term investments",
    )
    assert metric_matches_question(
        "How much did Target report in selling, general and administrative expenses?",
        "Selling, general and administrative expenses (SG&A)",
    )
    assert not metric_matches_question(
        "What were net earnings attributable to Starbucks?",
        "Net earnings attributable to noncontrolling interests",
    )
    assert metric_matches_question(
        "How much did Starbucks add to property, plant and equipment in fiscal 2025?",
        "Additions to property, plant and equipment",
    )
    assert metric_matches_question(
        "How much net cash did Lowe's provide from operating activities?",
        "Net cash provided by operating activities",
    )
    assert metric_matches_question(
        "How much net cash was used in investing activities?",
        "Net cash used in investing activities",
    )
