"""Evaluate deterministic two-report table lookups against labeled cases."""

from __future__ import annotations

import argparse
import json
import re
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from app.schemas.answers import AnswerResponse
from app.services.comparison import compare_report_values
from app.services.document_store import Document
from app.services.pdf_reader import extract_pdf_pages
from app.services.question_answering import _retrieve_bm25_scored_sources
from app.services.table_answering import _positioned_year_table_answer

DEFAULT_DATASET = (
    Path(__file__).resolve().parents[1] / "evaluation" / "multi_report_comparison_development.json"
)


def _normal_value(raw_value: str) -> str | None:
    raw = raw_value.strip()
    if raw in {"—", "–"}:
        return None
    currency = re.match(r"[$€£¥]\s*", raw)
    if currency:
        raw = raw[currency.end() :]
    negative = raw.startswith("(") and raw.endswith(")")
    if negative:
        raw = raw[1:-1]
    raw = raw.replace(",", "").replace(" ", "").removesuffix("%")
    try:
        value = Decimal(raw)
    except InvalidOperation:
        return None
    if negative:
        value = -value
    return format(value.normalize(), "f")


def _load_documents(dataset: dict[str, Any], root: Path) -> dict[str, Document]:
    documents = {}
    for document_id, relative_path in dataset["reports"].items():
        path = root / relative_path
        pages = extract_pdf_pages(path.read_bytes())
        documents[document_id] = Document(
            document_id=document_id,
            filename=path.name,
            pages=pages,
        )
    return documents


def evaluate_case(case: dict[str, Any], documents: dict[str, Document]) -> dict[str, Any]:
    answers: dict[str, AnswerResponse | None] = {}
    actual_values: dict[str, list[str | None] | None] = {}
    for document_id in case["document_ids"]:
        document = documents[document_id]
        sources = [
            result.source for result in _retrieve_bm25_scored_sources(document, case["question"])
        ]
        tables = [table for page in document.pages for table in page.year_tables]
        result = _positioned_year_table_answer(case["question"], sources, tables)
        answers[document_id] = result
        actual_values[document_id] = (
            [_normal_value(fact.raw_value) for fact in result.financial_facts]
            if result is not None
            else None
        )

    first_id, second_id = case["document_ids"]
    first_answer = answers[first_id]
    second_answer = answers[second_id]
    decision = compare_report_values(
        case["question"],
        first_id,
        documents[first_id].filename,
        first_answer or AnswerResponse(answer="", found_evidence=False, sources=[]),
        second_id,
        documents[second_id].filename,
        second_answer or AnswerResponse(answer="", found_evidence=False, sources=[]),
    )
    difference = decision.difference

    expected_values = case["expected_values"]
    value_checks = {
        document_id: actual_values[document_id] == expected_values[document_id]
        for document_id in case["document_ids"]
    }
    expected_difference = case["expected_difference"]
    expected_block_reason = case.get("expected_block_reason")
    if difference is None:
        difference_check = expected_difference is None
        actual_difference = None
    else:
        actual_difference = {
            "value": difference.difference_value,
            "unit": difference.unit,
            "direction": difference.direction,
            "higher_report": difference.higher_document_id,
        }
        difference_check = actual_difference == expected_difference
    block_reason_check = (
        decision.reason == expected_block_reason if "expected_block_reason" in case else None
    )

    return {
        "case_id": case["case_id"],
        "question": case["question"],
        "document_ids": case["document_ids"],
        "expected_values": expected_values,
        "actual_values": actual_values,
        "value_checks": value_checks,
        "expected_difference": expected_difference,
        "actual_difference": actual_difference,
        "expected_block_reason": expected_block_reason,
        "actual_block_reason": decision.reason,
        "block_reason_correct": block_reason_check,
        "difference_correct": difference_check,
        "passed": all(value_checks.values())
        and difference_check
        and block_reason_check is not False,
    }


def evaluate_dataset(dataset: dict[str, Any], root: Path) -> dict[str, Any]:
    documents = _load_documents(dataset, root)
    results = [evaluate_case(case, documents) for case in dataset["cases"]]
    total_value_checks = sum(len(result["value_checks"]) for result in results)
    correct_value_checks = sum(sum(result["value_checks"].values()) for result in results)
    return {
        "dataset": dataset["name"],
        "status": dataset["status"],
        "case_count": len(results),
        "passed_case_count": sum(result["passed"] for result in results),
        "report_value_accuracy": (
            correct_value_checks / total_value_checks if total_value_checks else None
        ),
        "difference_accuracy": (
            sum(result["difference_correct"] for result in results) / len(results)
            if results
            else None
        ),
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", nargs="?", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    dataset = json.loads(args.dataset.read_text())
    result = evaluate_dataset(dataset, args.dataset.resolve().parents[1])
    rendered = json.dumps(result, indent=2, ensure_ascii=False) + "\n"
    if args.output:
        args.output.write_text(rendered)
    else:
        sys.stdout.write(rendered)
    return 0 if result["passed_case_count"] == result["case_count"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
