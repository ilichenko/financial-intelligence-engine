"""Measure positioned-table extraction against labeled annual-report cases."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from app.schemas.answers import SourceExcerpt
from app.services.financial_table_parser import PositionedYearTable
from app.services.pdf_reader import extract_pdf_pages
from app.services.table_answering import _positioned_year_table_answer

ROOT = Path(__file__).resolve().parents[1]
CLASSIFICATION_PATH = ROOT / "evaluation" / "financial_extraction_case_classification.json"
VALIDATION_REPORTS = (
    (
        "independent_lowes_holdout_2026-11-22.json",
        "lowes-fy2025-annual-report.pdf",
        "Lowe's",
    ),
    (
        "independent_starbucks_holdout_2026-11-22.json",
        "starbucks-fy2025-annual-report.pdf",
        "Starbucks",
    ),
    (
        "independent_target_holdout_2026-11-22.json",
        "target-fy2025-annual-report.pdf",
        "Target",
    ),
)


def _evaluation_numbers(text: str) -> set[str]:
    """Normalize amounts without dropping 4-digit counts that resemble years."""
    return {
        value.replace(",", "")
        for value in re.findall(r"(?<![A-Za-z])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text)
    }


def load_case_classification() -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    raw = json.loads(CLASSIFICATION_PATH.read_text())
    by_id: dict[str, dict[str, Any]] = {}
    categories = raw["categories"]
    for category, details in categories.items():
        for case_id in details["case_ids"]:
            if case_id in by_id:
                raise ValueError(f"Case {case_id!r} belongs to multiple categories.")
            by_id[case_id] = {
                "category": category,
                "description": details["description"],
                "expected_path": details["expected_path"],
            }
    return by_id, categories


def _failure_reasons(
    has_answer: bool,
    expected: set[str],
    answer_values: set[str],
    cited_pages: list[int],
    allowed_pages: set[int],
) -> list[str]:
    if not has_answer:
        return ["no_positioned_table_answer"]
    reasons = []
    if not expected.issubset(answer_values):
        reasons.append("missing_or_wrong_expected_value")
    if not cited_pages:
        reasons.append("no_citation")
    elif not set(cited_pages).issubset(allowed_pages):
        reasons.append("citation_outside_labeled_pages")
    return reasons


def _classification_summary(cases: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    summary: dict[str, dict[str, Any]] = {}
    for case in cases:
        category = case["category"]
        group = summary.setdefault(
            category,
            {
                "case_count": 0,
                "passed": 0,
                "failure_reasons": Counter(),
            },
        )
        group["case_count"] += 1
        group["passed"] += int(case["passed"])
        group["failure_reasons"].update(case["failure_reasons"])
    return {
        category: {
            **values,
            "pass_rate": values["passed"] / values["case_count"],
            "failure_reasons": dict(values["failure_reasons"]),
        }
        for category, values in summary.items()
    }


def evaluate_report(dataset_name: str, pdf_name: str, company: str) -> dict[str, Any]:
    dataset = json.loads((ROOT / "evaluation" / dataset_name).read_text())
    document = dataset["documents"][0]
    filing_year = re.search(r"fy((?:19|20)\d{2})", document["document_id"], re.IGNORECASE)
    if filing_year is None:
        raise ValueError(f"No fiscal year found in {document['document_id']!r}.")
    pages = extract_pdf_pages((ROOT / "documents" / "validation" / pdf_name).read_bytes())
    tables: list[PositionedYearTable] = [table for page in pages for table in page.year_tables]
    table_pages = {table.page_number for table in tables}
    source_pages = [
        SourceExcerpt(
            page_number=page.page_number,
            excerpt=(
                f"Document metadata supplied at upload: company={company}; "
                f"filing=10-K; fiscal-year filing={filing_year.group(1)}.\n"
                f"PDF source text: {page.text}"
            ),
        )
        for page in pages
        if page.page_number in table_pages
    ]

    classification, _ = load_case_classification()
    cases = []
    for case in dataset["cases"]:
        gold_values = case.get("gold_numeric_values")
        if not gold_values:
            continue
        case_id = case["case_id"]
        if case_id not in classification:
            raise ValueError(f"No extraction classification for {case_id!r}.")
        result = _positioned_year_table_answer(case["question"], source_pages, tables)
        expected = set().union(*(_evaluation_numbers(str(value)) for value in gold_values))
        answer_values = _evaluation_numbers(result.answer) if result else set()
        cited_pages = [source.page_number for source in result.sources] if result else []
        allowed_pages = set(case.get("acceptable_citation_pages", case.get("relevant_pages", [])))
        failure_reasons = _failure_reasons(
            result is not None, expected, answer_values, cited_pages, allowed_pages
        )
        cases.append(
            {
                "case_id": case_id,
                "question": case["question"],
                **classification[case_id],
                "answer": result.answer if result else None,
                "expected_values": sorted(expected),
                "matched_values": sorted(expected & answer_values),
                "cited_pages": cited_pages,
                "acceptable_pages": sorted(allowed_pages),
                "failure_reasons": failure_reasons,
                "passed": not failure_reasons,
            }
        )

    return {
        "company": company,
        "dataset": dataset_name,
        "pdf": pdf_name,
        "numeric_case_count": len(cases),
        "passed": sum(case["passed"] for case in cases),
        "classification_summary": _classification_summary(cases),
        "cases": cases,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    reports = [evaluate_report(*spec) for spec in VALIDATION_REPORTS]
    case_count = sum(report["numeric_case_count"] for report in reports)
    pass_count = sum(report["passed"] for report in reports)
    classification, category_details = load_case_classification()
    all_case_ids = {
        case["case_id"]
        for name, _, _ in VALIDATION_REPORTS
        for case in json.loads((ROOT / "evaluation" / name).read_text())["cases"]
        if case.get("gold_numeric_values")
    }
    if all_case_ids != set(classification):
        missing = sorted(all_case_ids - set(classification))
        stale = sorted(set(classification) - all_case_ids)
        raise ValueError(f"Classification mismatch; missing={missing}, stale={stale}.")
    all_cases = [case for report in reports for case in report["cases"]]
    output = {
        "created": date.today().isoformat(),
        "scope": (
            "Standalone positioned-table answerer compared with 60 labeled numeric cases. "
            "The per-case categories distinguish standard statement lookups from note, KPI, "
            "derived, and composite questions that may need other extractors. This is not "
            "an end-to-end app accuracy score."
        ),
        "case_count": case_count,
        "passed": pass_count,
        "coverage": pass_count / case_count if case_count else 0,
        "classification_categories": {
            key: {"description": value["description"], "expected_path": value["expected_path"]}
            for key, value in category_details.items()
        },
        "classification_summary": _classification_summary(all_cases),
        "reports": reports,
    }
    destination = args.output or ROOT / "evaluation" / "reports" / (
        f"financial_extraction_coverage_{output['created']}.json"
    )
    if not destination.is_absolute():
        destination = ROOT / destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(output, indent=2, ensure_ascii=False) + "\n")
    print(
        f"Report: {destination.relative_to(ROOT) if destination.is_relative_to(ROOT) else destination}"
    )
    print(f"Positioned-table extraction: {pass_count}/{case_count} labeled numeric cases")
    print("Case breakdown:")
    for category, values in output["classification_summary"].items():
        print(f"  {category}: {values['passed']}/{values['case_count']}")
        for reason, count in values["failure_reasons"].items():
            print(f"    {reason}: {count}")
    for report in reports:
        print(f"{report['company']}: {report['passed']}/{report['numeric_case_count']}")
    return 0 if pass_count == case_count else 1


if __name__ == "__main__":
    raise SystemExit(main())
