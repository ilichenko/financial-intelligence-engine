"""Measure BM25 retrieval against a small, human-labeled question set."""

import argparse
import json
import os
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

from app.services.document_store import Document
from app.services.pdf_reader import PageText
from app.services.question_answering import MAX_SOURCES, retrieve_scored_sources

DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "retrieval_cases.json"
DEFAULT_THRESHOLDS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0, 14.0]


def evaluate_case(
    case: dict[str, Any], documents: dict[str, dict[str, Any]], k: int
) -> dict[str, Any]:
    """Run retrieval for one labeled question and calculate its ranking metrics."""
    report = documents[case["document_id"]]
    pages = [
        PageText(page_number=page["page_number"], text=page["text"]) for page in report["pages"]
    ]
    document = Document(
        document_id=report["document_id"],
        filename=report["source"],
        pages=pages,
    )
    expected_pages = set(case["relevant_pages"])
    retrieved = retrieve_scored_sources(document, case["question"], limit=k)
    retrieved_pages = [item.source.page_number for item in retrieved]
    relevant_ranks = [
        rank
        for rank, page_number in enumerate(retrieved_pages, start=1)
        if page_number in expected_pages
    ]

    result = {
        "case_id": case["case_id"],
        "document": report["source"],
        "question": case["question"],
        "expected_pages": sorted(expected_pages),
        "retrieved_pages": retrieved_pages,
        "retrieved_page_scores": [
            {
                "page_number": item.source.page_number,
                "retrieval_score": round(item.score, 6),
            }
            for item in retrieved
        ],
        "recall": (
            len(set(retrieved_pages) & expected_pages) / len(expected_pages)
            if expected_pages
            else None
        ),
        "reciprocal_rank": 1 / min(relevant_ranks) if relevant_ranks else 0.0,
        "false_positive": not expected_pages and bool(retrieved_pages),
    }
    if "annotation_note" in case:
        result["annotation_note"] = case["annotation_note"]
    return result


def evaluate_dataset(
    cases: list[dict[str, Any]],
    documents: dict[str, dict[str, Any]],
    k: int = MAX_SOURCES,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Return aggregate retrieval metrics and per-question results."""
    if k < 1:
        raise ValueError("k must be at least 1")
    if not cases:
        raise ValueError("The evaluation dataset must contain at least one case")

    results = [evaluate_case(case, documents, k) for case in cases]
    retrieval_provider = os.getenv("RETRIEVAL_PROVIDER", "bm25").strip().lower()
    answerable = [result for result in results if result["recall"] is not None]
    unanswerable = [result for result in results if result["recall"] is None]
    threshold_values = DEFAULT_THRESHOLDS if thresholds is None else thresholds

    return {
        "k": k,
        "retrieval_provider": retrieval_provider,
        "score_note": (
            "BM25 scores are raw ranking values, not probabilities or calibrated confidence."
            if retrieval_provider == "bm25"
            else "Cosine similarities are ranking values, not probabilities."
            if retrieval_provider == "vector"
            else "Hybrid reciprocal-rank fusion scores are ranking values, not probabilities."
        ),
        "case_count": len(results),
        "answerable_case_count": len(answerable),
        "unanswerable_case_count": len(unanswerable),
        "recall_at_k": mean(result["recall"] for result in answerable) if answerable else None,
        "mrr_at_k": mean(result["reciprocal_rank"] for result in answerable)
        if answerable
        else None,
        "hit_rate_at_k": (
            mean(result["reciprocal_rank"] > 0 for result in answerable) if answerable else None
        ),
        "unanswerable_false_positive_rate": (
            mean(result["false_positive"] for result in unanswerable) if unanswerable else None
        ),
        "threshold_sweep": (
            [evaluate_threshold(results, threshold, k) for threshold in threshold_values]
            if retrieval_provider == "bm25"
            else []
        ),
        "results": results,
    }


def evaluate_threshold(results: list[dict[str, Any]], threshold: float, k: int) -> dict[str, Any]:
    """Measure retrieval quality when pages below a raw BM25 cutoff are removed."""
    answerable_recalls: list[float] = []
    answerable_reciprocal_ranks: list[float] = []
    unanswerable_false_positives: list[bool] = []

    for result in results:
        expected_pages = set(result["expected_pages"])
        retrieved_pages = [
            item["page_number"]
            for item in result["retrieved_page_scores"]
            if item["retrieval_score"] >= threshold
        ][:k]
        relevant_ranks = [
            rank
            for rank, page_number in enumerate(retrieved_pages, start=1)
            if page_number in expected_pages
        ]

        if expected_pages:
            answerable_recalls.append(
                len(set(retrieved_pages) & expected_pages) / len(expected_pages)
            )
            answerable_reciprocal_ranks.append(1 / min(relevant_ranks) if relevant_ranks else 0.0)
        else:
            unanswerable_false_positives.append(bool(retrieved_pages))

    return {
        "min_bm25_score": threshold,
        "recall_at_k": mean(answerable_recalls) if answerable_recalls else None,
        "mrr_at_k": mean(answerable_reciprocal_ranks) if answerable_reciprocal_ranks else None,
        "hit_rate_at_k": (
            mean(rank > 0 for rank in answerable_reciprocal_ranks)
            if answerable_reciprocal_ranks
            else None
        ),
        "unanswerable_false_positive_rate": (
            mean(unanswerable_false_positives) if unanswerable_false_positives else None
        ),
        "unanswerable_abstention_rate": (
            1 - mean(unanswerable_false_positives) if unanswerable_false_positives else None
        ),
    }


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=DEFAULT_DATASET,
        help=f"JSON evaluation dataset (default: {DEFAULT_DATASET})",
    )
    parser.add_argument("--k", type=int, default=MAX_SOURCES, help="Top-k pages to evaluate")
    parser.add_argument(
        "--thresholds",
        default=",".join(str(value) for value in DEFAULT_THRESHOLDS),
        help="Comma-separated raw BM25 cutoffs to sweep",
    )
    args = parser.parse_args()

    try:
        thresholds = [float(value.strip()) for value in args.thresholds.split(",")]
    except ValueError:
        parser.error("--thresholds must be comma-separated numbers")
    if not thresholds or any(value < 0 for value in thresholds):
        parser.error("--thresholds must contain non-negative numbers")

    with args.dataset.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)
    documents = {document["document_id"]: document for document in dataset["documents"]}

    print(
        json.dumps(
            evaluate_dataset(dataset["cases"], documents, k=args.k, thresholds=thresholds),
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
