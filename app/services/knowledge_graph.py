"""A small in-process graph assembled from saved annual reports."""

from dataclasses import dataclass, field

from app.services.document_store import Document
from app.services.financial_table_parser import PositionedYearTable
from app.services.metric_matching import canonical_metric
from app.services.risk_evidence import risk_mentions


@dataclass(frozen=True)
class GraphNode:
    """An entity with a stable graph ID and kind-specific properties."""

    id: str
    kind: str
    properties: dict[str, object]


@dataclass(frozen=True)
class GraphEdge:
    """A directed relationship between two existing nodes."""

    source_id: str
    relation: str
    target_id: str


@dataclass
class ResearchGraph:
    """Report entities and their links to financial and narrative evidence."""

    nodes: dict[str, GraphNode] = field(default_factory=dict)
    edges: list[GraphEdge] = field(default_factory=list)

    def add_node(self, node: GraphNode) -> None:
        """Reject conflicting definitions of the same entity."""
        existing = self.nodes.get(node.id)
        if existing is not None and existing != node:
            raise ValueError(f"Conflicting graph node ID: {node.id}")
        self.nodes[node.id] = node

    def add_edge(self, source_id: str, relation: str, target_id: str) -> None:
        """Link existing nodes once per relationship."""
        if source_id not in self.nodes or target_id not in self.nodes:
            raise ValueError("Both graph edge endpoints must exist first.")
        edge = GraphEdge(source_id, relation, target_id)
        if edge not in self.edges:
            self.edges.append(edge)


def _add_page(graph: ResearchGraph, report_id: str, page_number: int) -> str:
    page_id = f"page:{report_id}:{page_number}"
    graph.add_node(
        GraphNode(
            id=page_id,
            kind="evidence_page",
            properties={"report_id": report_id, "page_number": page_number},
        )
    )
    graph.add_edge(page_id, "belongs_to", f"report:{report_id}")
    return page_id


def _add_table_facts(
    graph: ResearchGraph,
    report_id: str,
    company_id: str,
    table: PositionedYearTable,
    table_index: int,
) -> None:
    report_node_id = f"report:{report_id}"
    for row_index, row in enumerate(table.rows, start=1):
        values = [
            (year, value, "percentage" if "%" in value else "amount")
            for year, value in row.values_by_year.items()
        ]
        values.extend(
            (year, value, "percentage") for year, value in (row.percentages_by_year or {}).items()
        )
        for period_label, raw_value, value_type in values:
            if raw_value is None or not str(raw_value).strip():
                continue
            period_id = f"period:{company_id}:{period_label}"
            graph.add_node(
                GraphNode(
                    id=period_id,
                    kind="fiscal_period",
                    properties={"company_id": company_id, "reported_label": period_label},
                )
            )
            graph.add_edge(report_node_id, "covers_period", period_id)

            fact_id = (
                f"fact:{report_id}:{table.page_number}:{table_index}:"
                f"{row_index}:{period_label}:{value_type}"
            )
            graph.add_node(
                GraphNode(
                    id=fact_id,
                    kind="financial_fact",
                    properties={
                        "metric": canonical_metric(row.label, section=row.section),
                        "reported_label": row.label,
                        "section": row.section,
                        "period_label": period_label,
                        "raw_value": str(raw_value),
                        "value_type": value_type,
                        "unit_context": table.unit_context,
                        "page_number": table.page_number,
                        "table_index": table_index,
                        "row_index": row_index,
                    },
                )
            )
            graph.add_edge(report_node_id, "reports_fact", fact_id)
            graph.add_edge(fact_id, "for_period", period_id)
            graph.add_edge(fact_id, "supported_by", _add_page(graph, report_id, table.page_number))


def build_research_graph(documents: list[Document]) -> ResearchGraph:
    """Build company, report, period, fact, risk, and page nodes in memory."""
    graph = ResearchGraph()
    for document in documents:
        company_name = document.company_name or "Unspecified company"
        company_id = f"company:{company_name.casefold()}"
        report_id = document.document_id
        report_node_id = f"report:{report_id}"
        graph.add_node(
            GraphNode(
                id=company_id,
                kind="company",
                properties={"name": company_name},
            )
        )
        graph.add_node(
            GraphNode(
                id=report_node_id,
                kind="report",
                properties={
                    "document_id": report_id,
                    "filename": document.filename,
                    "filing_type": document.filing_type,
                    "fiscal_year": document.fiscal_year,
                },
            )
        )
        graph.add_edge(company_id, "has_report", report_node_id)

        for page in document.pages:
            for table_index, table in enumerate(page.year_tables, start=1):
                _add_table_facts(graph, report_id, company_id, table, table_index)

        for mention_index, (page_number, quote) in enumerate(risk_mentions(document), start=1):
            mention_id = f"risk:{report_id}:{page_number}:{mention_index}"
            graph.add_node(
                GraphNode(
                    id=mention_id,
                    kind="risk_mention",
                    properties={
                        "text": quote,
                        "page_number": page_number,
                        "extraction": "verbatim sentence from Item 1A",
                    },
                )
            )
            graph.add_edge(report_node_id, "discloses_risk", mention_id)
            graph.add_edge(mention_id, "supported_by", _add_page(graph, report_id, page_number))
    return graph
