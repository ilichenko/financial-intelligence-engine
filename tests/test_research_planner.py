from app.services.research_planner import plan_research


def test_vertex_supports_cross_report_narrative() -> None:
    assert (
        plan_research("Compare the risks", report_count=2, provider="vertex")
        == "cross_report_narrative"
    )


def test_planner_routes_bounded_workflows() -> None:
    assert (
        plan_research("How has profitability changed?", report_count=1, provider="local")
        == "profitability"
    )
    assert (
        plan_research("Compare the risks", report_count=2, provider="local")
        == "cross_report_narrative"
    )
    assert (
        plan_research("What risks are named?", report_count=1, provider="local")
        == "report_evidence"
    )
    assert (
        plan_research("What risks are named?", report_count=2, provider="extractive")
        == "report_evidence"
    )
