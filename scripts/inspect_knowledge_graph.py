"""Build and print a small view of the graph from saved reports."""

from collections import Counter

from dotenv import load_dotenv

from app.services.knowledge_graph import build_research_graph
from app.storage import create_document_store


def main() -> None:
    load_dotenv()
    store = create_document_store()
    documents = [
        document
        for summary in store.list_documents()
        if (document := store.get(summary.document_id)) is not None
    ]
    graph = build_research_graph(documents)
    print(f"Reports loaded: {len(documents)}")
    print("Nodes:", dict(Counter(node.kind for node in graph.nodes.values())))
    print("Edges:", dict(Counter(edge.relation for edge in graph.edges)))

    facts = [
        node
        for node in graph.nodes.values()
        if node.kind == "financial_fact"
        and any(
            word in str(node.properties["reported_label"]).casefold()
            for word in ("cost", "research", "selling", "administrative")
        )
    ]
    for fact in facts[:3]:
        page = next(
            graph.nodes[edge.target_id]
            for edge in graph.edges
            if edge.source_id == fact.id and edge.relation == "supported_by"
        )
        print(
            "Fact:",
            fact.properties["reported_label"],
            fact.properties["period_label"],
            fact.properties["raw_value"],
            fact.properties["unit_context"],
            f"PDF page {page.properties['page_number']}",
        )

    risk = next(
        (node for node in graph.nodes.values() if node.kind == "risk_mention"),
        None,
    )
    if risk:
        page = next(
            graph.nodes[edge.target_id]
            for edge in graph.edges
            if edge.source_id == risk.id and edge.relation == "supported_by"
        )
        print(
            "Risk mention:",
            str(risk.properties["text"])[:240],
            f"PDF page {page.properties['page_number']}",
        )


if __name__ == "__main__":
    main()
