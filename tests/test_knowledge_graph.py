import pytest

from app.services.document_store import Document
from app.services.financial_table_parser import FinancialTableRow, PositionedYearTable
from app.services.knowledge_graph import GraphNode, ResearchGraph, build_research_graph
from app.services.pdf_reader import PageText


def test_graph_rejects_conflicting_nodes_and_missing_edge_endpoints() -> None:
    graph = ResearchGraph()
    graph.add_node(GraphNode("company:apple", "company", {"name": "Apple"}))
    graph.add_node(GraphNode("company:apple", "company", {"name": "Apple"}))

    with pytest.raises(ValueError, match="Conflicting graph node ID"):
        graph.add_node(GraphNode("company:apple", "company", {"name": "Other"}))
    with pytest.raises(ValueError, match="edge endpoints"):
        graph.add_edge("company:apple", "has_report", "report:missing")


def test_graph_build_links_report_period_facts_risk_and_source_pages() -> None:
    table = PositionedYearTable(
        page_number=4,
        years=("2026", "2025"),
        unit_context="($ in millions)",
        rows=(
            FinancialTableRow(
                "Total net sales",
                {"2026": "478,834", "2025": "416,161"},
                percentages_by_year={"2026": "48.8%", "2025": "46.9%"},
            ),
        ),
    )
    document = Document(
        document_id="apple-fy2026",
        filename="apple-10k.pdf",
        pages=[
            PageText(page_number=4, text="Financial statements", year_tables=(table,)),
            PageText(
                page_number=10,
                text=(
                    "Item 1A. Risk Factors\n"
                    "Supply disruptions may increase component costs and affect product availability.\n"
                    "Item 1B. Unresolved Staff Comments"
                ),
            ),
        ],
        company_name="Apple Inc.",
        filing_type="10-K",
        fiscal_year="2026",
    )

    graph = build_research_graph([document])
    fact_nodes = [node for node in graph.nodes.values() if node.kind == "financial_fact"]
    risk_nodes = [node for node in graph.nodes.values() if node.kind == "risk_mention"]

    assert graph.nodes["company:apple inc."].properties["name"] == "Apple Inc."
    assert graph.nodes["report:apple-fy2026"].properties["fiscal_year"] == "2026"
    assert {node.properties["value_type"] for node in fact_nodes} == {"amount", "percentage"}
    assert {
        node.properties["reported_label"]
        for node in graph.nodes.values()
        if node.kind == "fiscal_period"
    } == {"2025", "2026"}
    assert len(risk_nodes) == 1
    assert risk_nodes[0].properties["page_number"] == 10
    assert any(
        edge.source_id == "fact:apple-fy2026:4:1:1:2026:amount"
        and edge.relation == "supported_by"
        and edge.target_id == "page:apple-fy2026:4"
        for edge in graph.edges
    )
