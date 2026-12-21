"""Compare BM25, vector, and hybrid retrieval on a labeled pilot dataset."""

import argparse
import json
import os
from pathlib import Path

from dotenv import load_dotenv

from app.storage import create_document_store
from scripts.evaluate_retrieval import DEFAULT_THRESHOLDS, evaluate_dataset

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = ROOT / "evaluation" / "vector_search_pilot_2026-12-04_expanded.json"
DEFAULT_OUTPUT = (
    ROOT / "evaluation" / "reports" / "vector_search_pilot_2026-12-04_expanded_comparison.json"
)


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--k", type=int, default=3, help="Number of pages to compare")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    store = create_document_store()
    documents = {}
    source_datasets = {}
    for report in dataset["reports"]:
        if "source_dataset" in report:
            source_name = report["source_dataset"]
            if source_name not in source_datasets:
                source_path = ROOT / "evaluation" / source_name
                source_datasets[source_name] = json.loads(source_path.read_text(encoding="utf-8"))
            source_document = next(
                item
                for item in source_datasets[source_name]["documents"]
                if item["document_id"] == report["source_document_id"]
            )
            documents[report["document_id"]] = {
                "document_id": report["document_id"],
                "source": source_document["source"],
                "pages": source_document["pages"],
            }
        else:
            document = store.get(report["document_id"])
            if document is None:
                parser.error(
                    f"Report not found in the configured document store: {report['document_id']}"
                )
            documents[document.document_id] = {
                "document_id": document.document_id,
                "source": document.filename,
                "pages": [
                    {"page_number": page.page_number, "text": page.text} for page in document.pages
                ],
            }

    comparisons = {}
    for provider in ("bm25", "vector", "hybrid"):
        os.environ["RETRIEVAL_PROVIDER"] = provider
        comparisons[provider] = evaluate_dataset(
            dataset["cases"], documents, k=args.k, thresholds=DEFAULT_THRESHOLDS
        )

    notes = [
        dataset["status"],
        "Vector and hybrid runs use the configured local embedding model; missing report embeddings are generated during the run.",
        "Unanswerable false-positive rate measures whether any page was retrieved; no abstention threshold is applied.",
    ]
    if any("source_dataset" in report for report in dataset["reports"]):
        notes.append(
            "Reports loaded from prior evaluation datasets use in-process vector search because they are not saved app reports; the two Apple reports exercise PostgreSQL pgvector search."
        )

    result = {
        "dataset": dataset["name"],
        "dataset_role": dataset["dataset_role"],
        "k": args.k,
        "notes": notes,
        "providers": comparisons,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                provider: {
                    key: metrics[key]
                    for key in (
                        "recall_at_k",
                        "mrr_at_k",
                        "hit_rate_at_k",
                        "unanswerable_false_positive_rate",
                    )
                }
                for provider, metrics in comparisons.items()
            },
            indent=2,
        )
    )
    print(f"Detailed results: {args.output}")


if __name__ == "__main__":
    main()
