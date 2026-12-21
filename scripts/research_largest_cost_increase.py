"""Run the graph query for a company's largest annual operating-cost increase."""

import argparse
import json

from dotenv import load_dotenv

from app.services.graph_research import research_largest_cost_increase
from app.services.knowledge_graph import build_research_graph
from app.storage import create_document_store


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--company", help="Company name when multiple companies are saved")
    args = parser.parse_args()

    store = create_document_store()
    documents = [
        document
        for summary in store.list_documents()
        if (document := store.get(summary.document_id)) is not None
    ]
    result = research_largest_cost_increase(
        build_research_graph(documents), company_name=args.company
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
