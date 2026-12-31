"""Choose a bounded research workflow from a user's question."""

from app.services.metric_matching import asks_for_narrative_comparison
from app.services.profitability_research import is_cost_increase_question, is_profitability_question


def plan_research(question: str, *, report_count: int, provider: str) -> str:
    """Route questions to existing workflows; this is not an autonomous agent."""
    if is_profitability_question(question) or is_cost_increase_question(question):
        return "profitability"
    if (
        report_count > 1
        and provider in {"local", "openai", "vertex"}
        and asks_for_narrative_comparison(question)
    ):
        return "cross_report_narrative"
    return "report_evidence"
