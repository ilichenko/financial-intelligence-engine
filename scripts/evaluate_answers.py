"""Evaluate local-model answerability and citations on the labeled report set."""

import argparse
import hashlib
import json
import os
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from statistics import mean
from typing import Any

from dotenv import load_dotenv

from app.services.answer_generator import (
    AnswerGenerationError,
    generate_grounded_answer,
)
from app.services.answer_validation import ABSTENTION
from app.services.document_store import Document
from app.services.pdf_reader import PageText
from app.services.question_answering import retrieve_sources

DEFAULT_DATASET = Path(__file__).resolve().parents[1] / "evaluation" / "retrieval_cases.json"


def evaluate_case(case: dict[str, Any], documents: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Ask the configured local model and compare its decision with the label."""
    report = documents[case["document_id"]]
    document = Document(
        document_id=report["document_id"],
        filename=report["source"],
        pages=[
            PageText(page_number=page["page_number"], text=page["text"]) for page in report["pages"]
        ],
    )
    expected_pages = set(case["relevant_pages"])
    acceptable_citation_pages = set(case.get("acceptable_citation_pages", case["relevant_pages"]))
    retrieved_sources = retrieve_sources(document, case["question"])
    generation_error = None
    try:
        answer = generate_grounded_answer(case["question"], retrieved_sources)
    except AnswerGenerationError as exc:
        answer = None
        generation_error = f"{type(exc).__name__}: {exc}"
    # Abstention responses retain retrieved excerpts for transparency; those
    # excerpts are not model citations, so count citations only on answered cases.
    cited_pages = (
        [source.page_number for source in answer.sources]
        if answer is not None and answer.found_evidence
        else []
    )
    expected_answerable = bool(expected_pages)
    answered = answer is not None and answer.found_evidence
    gold_numeric_values = _normalized_financial_numbers(case.get("gold_answer") or "")
    answer_numeric_values = _normalized_financial_numbers(
        answer.answer if answer is not None and answered else ""
    )
    contains_all_gold_numeric_values = (
        gold_numeric_values.issubset(answer_numeric_values)
        if expected_answerable and gold_numeric_values
        else None
    )

    if expected_answerable and answered:
        outcome = "true_positive"
    elif expected_answerable:
        outcome = "false_negative"
    elif answered:
        outcome = "false_positive"
    else:
        outcome = "true_negative"

    return {
        "case_id": case["case_id"],
        "document": report["source"],
        "question": case["question"],
        "case_type": case.get("case_type"),
        "gold_answer": case.get("gold_answer"),
        "gold_numeric_values": sorted(gold_numeric_values),
        "contains_all_gold_numeric_values": contains_all_gold_numeric_values,
        "expected_answerable": expected_answerable,
        "answered": answered,
        "outcome": outcome,
        "expected_evidence_pages": sorted(acceptable_citation_pages),
        "retrieved_pages": [source.page_number for source in retrieved_sources],
        "retrieved_excerpts": [
            {"page_number": source.page_number, "excerpt": source.excerpt}
            for source in retrieved_sources
        ],
        "cited_pages": cited_pages,
        "answer_method": answer.method if answer else "local model generation failed",
        "citation_matches_expected_evidence": bool(set(cited_pages) & acceptable_citation_pages),
        "answer": answer.answer if answer else ABSTENTION,
        "generation_error": generation_error,
    }


def _normalized_financial_numbers(text: str) -> set[str]:
    """Compare exact amounts after normalizing million/billion display scales."""
    number_pattern = re.compile(r"(?<![A-Za-z])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
    normalized: set[str] = set()
    for match in number_pattern.finditer(text):
        raw = match.group(0).replace(",", "")
        if raw.isdigit() and 1900 <= int(raw) <= 2100:
            continue
        if (
            raw.isdigit()
            and 1 <= int(raw) <= 31
            and re.search(
                r"\b(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|"
                r"jun(?:e)?|jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|"
                r"nov(?:ember)?|dec(?:ember)?)\s+$",
                text[: match.start()],
                re.IGNORECASE,
            )
            and re.match(r"\s*,?\s*(?:19|20)\d{2}\b", text[match.end() :])
        ):
            continue
        try:
            amount = Decimal(raw)
        except InvalidOperation:
            continue
        unit_match = re.match(
            r"\s*(million|millions|billion|billions)\b",
            text[match.end() :],
            re.IGNORECASE,
        )
        if unit_match and unit_match.group(1).casefold().startswith("billion"):
            amount *= 1000
        # Keep values in raw reported units except that billions convert to
        # millions. This preserves percentage, per-share, and plain counts.
        normalized.add(format(amount.normalize(), "f"))
    return normalized


def evaluate_answers(
    cases: list[dict[str, Any]],
    documents: dict[str, dict[str, Any]],
    model_name: str,
    checkpoint_path: Path | None = None,
    resume: bool = False,
) -> dict[str, Any]:
    """Run the answer flow and summarize answerability and citation metrics."""
    if not cases:
        raise ValueError("The evaluation dataset must contain at least one case")

    provider = os.getenv("RETRIEVAL_PROVIDER", "bm25").strip().lower()
    signature_hash = hashlib.sha256()
    signature_hash.update(
        json.dumps(
            {
                "model": model_name,
                "provider": provider,
                "cases": [(case["case_id"], case["question"]) for case in cases],
            },
            ensure_ascii=False,
            sort_keys=True,
        ).encode()
    )
    for document_id in sorted(documents):
        document = documents[document_id]
        signature_hash.update(document_id.encode())
        for page in document["pages"]:
            signature_hash.update(str(page["page_number"]).encode())
            signature_hash.update(page["text"].encode())
    # Never mix results from different verifier or retrieval implementations.
    project_root = Path(__file__).resolve().parents[1]
    for relative_path in (
        "scripts/evaluate_answers.py",
        "app/services/answer_generator.py",
        "app/services/answer_validation.py",
        "app/services/table_answering.py",
        "app/services/question_answering.py",
    ):
        signature_hash.update((project_root / relative_path).read_bytes())
    signature = signature_hash.hexdigest()

    results: list[dict[str, Any]] = []
    completed_ids: set[str] = set()
    if checkpoint_path:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            if not checkpoint_path.exists():
                raise ValueError(f"Checkpoint does not exist: {checkpoint_path}")
            with checkpoint_path.open(encoding="utf-8") as checkpoint_file:
                header = json.loads(checkpoint_file.readline())
                if header != {"format": 1, "signature": signature}:
                    raise ValueError(
                        "Checkpoint does not match this dataset, model, or retrieval configuration."
                    )
                for line in checkpoint_file:
                    result = json.loads(line)
                    case_id = result.get("case_id")
                    if case_id not in {case["case_id"] for case in cases}:
                        raise ValueError(f"Unexpected case in checkpoint: {case_id}")
                    if case_id in completed_ids:
                        raise ValueError(f"Duplicate case in checkpoint: {case_id}")
                    results.append(result)
                    completed_ids.add(case_id)
            print(
                f"Resuming from checkpoint: {len(results)}/{len(cases)} cases complete",
                file=sys.stderr,
            )
        else:
            with checkpoint_path.open("w", encoding="utf-8") as checkpoint_file:
                checkpoint_file.write(json.dumps({"format": 1, "signature": signature}) + "\n")

    for index, case in enumerate(cases, start=1):
        if case["case_id"] in completed_ids:
            continue
        print(f"Evaluating {index}/{len(cases)}: {case['case_id']}", file=sys.stderr)
        result = evaluate_case(case, documents)
        results.append(result)
        if checkpoint_path:
            with checkpoint_path.open("a", encoding="utf-8") as checkpoint_file:
                checkpoint_file.write(json.dumps(result, ensure_ascii=False) + "\n")

    true_positives = sum(result["outcome"] == "true_positive" for result in results)
    false_positives = sum(result["outcome"] == "false_positive" for result in results)
    true_negatives = sum(result["outcome"] == "true_negative" for result in results)
    false_negatives = sum(result["outcome"] == "false_negative" for result in results)
    answerable = [result for result in results if result["expected_answerable"]]
    unanswerable = [result for result in results if not result["expected_answerable"]]
    answered = [result for result in results if result["answered"]]
    numeric_gold = [
        result for result in results if result["contains_all_gold_numeric_values"] is not None
    ]
    numeric_gold_answered = [result for result in numeric_gold if result["answered"]]
    numeric_gold_correct = [
        result for result in numeric_gold if result["contains_all_gold_numeric_values"] is True
    ]
    cited_pages = [page for result in answered for page in result["cited_pages"]]
    relevant_citations = [
        page
        for result in answered
        for page in result["cited_pages"]
        if page in result["expected_evidence_pages"]
    ]

    return {
        "model": model_name,
        "retrieval_provider": provider,
        "case_count": len(results),
        "answerable_case_count": len(answerable),
        "unanswerable_case_count": len(unanswerable),
        "confusion_counts": {
            "true_positive": true_positives,
            "false_positive": false_positives,
            "true_negative": true_negatives,
            "false_negative": false_negatives,
        },
        "generation_error_count": sum(result["generation_error"] is not None for result in results),
        "answer_precision": (
            true_positives / (true_positives + false_positives)
            if true_positives + false_positives
            else None
        ),
        "answer_recall": (
            true_positives / (true_positives + false_negatives)
            if true_positives + false_negatives
            else None
        ),
        "numeric_gold_case_count": len(numeric_gold),
        "numeric_gold_value_match_count": len(numeric_gold_correct),
        "numeric_gold_value_match_rate_among_answered": (
            len(numeric_gold_correct) / len(numeric_gold_answered)
            if numeric_gold_answered
            else None
        ),
        "numeric_gold_value_match_recall": (
            len(numeric_gold_correct) / len(numeric_gold) if numeric_gold else None
        ),
        "unanswerable_false_answer_rate": (
            false_positives / len(unanswerable) if unanswerable else None
        ),
        "unanswerable_abstention_rate": (
            true_negatives / len(unanswerable) if unanswerable else None
        ),
        "answerable_citation_coverage": (
            mean(
                result["answered"] and result["citation_matches_expected_evidence"]
                for result in answerable
            )
            if answerable
            else None
        ),
        "supported_citation_precision": (
            len(relevant_citations) / len(cited_pages) if cited_pages else None
        ),
        "citation_note": (
            "Citation metrics compare model citations with labeled evidence pages; "
            "they are a review aid, not proof that every claim is supported. Generation "
            "errors are recorded separately and count operationally as abstentions."
        ),
        "results": results,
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
    parser.add_argument(
        "--answerable-only",
        action="store_true",
        help="Evaluate only cases labeled as answerable",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        help="Evaluate only this case ID (repeat the option for multiple cases)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Save the detailed JSON report to this path instead of printing it",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        help="Append each completed case to this JSONL file so long runs can resume",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume completed cases from --checkpoint after verifying the evaluation inputs",
    )
    args = parser.parse_args()
    if args.resume and not args.checkpoint:
        parser.error("--resume requires --checkpoint")

    provider = os.getenv("AI_PROVIDER", "extractive").strip().lower()
    if provider != "local":
        parser.error(
            "Answer evaluation only supports local inference. Set AI_PROVIDER=local in .env."
        )

    with args.dataset.open(encoding="utf-8") as dataset_file:
        dataset = json.load(dataset_file)
    cases = dataset["cases"]
    if args.answerable_only:
        cases = [case for case in cases if case["relevant_pages"]]
    if args.case_id:
        requested_ids = set(args.case_id)
        cases = [case for case in cases if case["case_id"] in requested_ids]
        missing_ids = requested_ids - {case["case_id"] for case in cases}
        if missing_ids:
            parser.error(f"Unknown case ID(s): {', '.join(sorted(missing_ids))}")
    documents = {document["document_id"]: document for document in dataset["documents"]}
    model_name = os.getenv("LOCAL_MODEL", "gpt-oss:20b")
    try:
        report = evaluate_answers(
            cases,
            documents,
            model_name,
            checkpoint_path=args.checkpoint,
            resume=args.resume,
        )
    except ValueError as exc:
        parser.error(str(exc))
    report_json = json.dumps(report, indent=2, ensure_ascii=False)

    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report_json + "\n", encoding="utf-8")
        print(f"Saved detailed report to {args.output}")
        print(
            json.dumps({key: value for key, value in report.items() if key != "results"}, indent=2)
        )
    else:
        print(report_json)


if __name__ == "__main__":
    main()
