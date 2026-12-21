"""Run labeled deterministic checks for profitability research."""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.services.document_store import Document, DocumentStoreUnavailableError
from app.services.financial_table_parser import FinancialTableRow, PositionedYearTable
from app.services.management_discussion import management_discussion_pages
from app.services.pdf_reader import PageText, extract_pdf_pages
from app.services.profitability_research import research_profitability
from app.services.question_answering import retrieve_sources

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "profitability_workflow_cases.json"


def _check_case(case: dict[str, Any], document: Document) -> dict[str, Any]:
    result = research_profitability([document], case["question"])
    answer = result.reports[0].answer
    pages = sorted({source.page_number for source in result.sources})
    checks = {
        "expected_text": all(text in answer for text in case["expected_text"]),
        "expected_pages": set(case.get("expected_pages", [])).issubset(pages),
        "source_pages_valid": all(1 <= page <= len(document.pages) for page in pages),
        "conflict_count": len(result.conflicts) == case.get("expected_conflicts", 0),
    }
    if "expected_order" in case:
        positions = [answer.find(item) for item in case["expected_order"]]
        checks["expected_order"] = all(
            position >= 0 for position in positions
        ) and positions == sorted(positions)
    return {
        "id": case["id"],
        "question": case["question"],
        "answer": answer,
        "citation_pages": pages,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _synthetic_checks() -> list[dict[str, Any]]:
    base = PositionedYearTable(
        page_number=1,
        years=("2025",),
        unit_context="($ in millions)",
        rows=(FinancialTableRow("Total net sales", {"2025": "100"}),),
    )
    missing = Document("missing", "missing.pdf", [PageText(1, "Sales", (base,))])
    missing_result = research_profitability([missing])
    missing_ok = "Missing statement evidence:" in missing_result.reports[0].answer

    conflicting = PositionedYearTable(
        page_number=1,
        years=("2025",),
        unit_context="($ in millions)",
        rows=(FinancialTableRow("Total net sales", {"2025": "101"}),),
    )
    conflict_doc = Document(
        "conflict",
        "conflict.pdf",
        [PageText(1, "Sales", (base, conflicting))],
    )
    conflict_result = research_profitability([conflict_doc])
    conflict_ok = (
        len(conflict_result.conflicts) == 1
        and conflict_result.conflicts[0].metric == "Revenue"
        and "Revenue" in conflict_result.reports[0].answer
    )
    return [
        {"id": "missing-metrics-abstained", "passed": missing_ok},
        {"id": "conflicting-values-reported", "passed": conflict_ok},
    ]


def _driver_scope_check(document: Document, case: dict[str, Any]) -> dict[str, Any]:
    mda_pages = management_discussion_pages(document)
    previous_provider = os.environ.get("RETRIEVAL_PROVIDER")
    os.environ["RETRIEVAL_PROVIDER"] = "bm25"
    try:
        ranked = retrieve_sources(
            document, case["driver_retrieval_query"], limit=len(document.pages)
        )
    finally:
        if previous_provider is None:
            os.environ.pop("RETRIEVAL_PROVIDER", None)
        else:
            os.environ["RETRIEVAL_PROVIDER"] = previous_provider
    scoped = [source for source in ranked if source.page_number in mda_pages][:7]
    pages = sorted({source.page_number for source in scoped})
    checks = {
        "driver_pages_are_in_item_7_mda": bool(pages) and all(page in mda_pages for page in pages),
        "known_mda_driver_page_retrieved": set(case["expected_driver_pages"]).issubset(pages),
        "risk_factor_page_excluded": not set(case["excluded_pages"]).intersection(pages),
    }
    return {
        "id": case["id"],
        "mda_pages": sorted(mda_pages),
        "driver_evidence_pages": pages,
        "checks": checks,
        "passed": all(checks.values()),
    }


def _saved_apple_case(case: dict[str, Any], document: Document | None = None) -> dict[str, Any]:
    if document is None and not os.getenv("DATABASE_URL"):
        return {"id": "apple-fy2026", "status": "skipped: DATABASE_URL not configured"}
    if document is None:
        try:
            from app.services.postgres_document_store import PostgresDocumentStore

            store = PostgresDocumentStore(os.environ["DATABASE_URL"])
            candidates = [
                item
                for item in store.list_documents()
                if (item.company_name or "").casefold() == case["company_name"].casefold()
                and item.fiscal_year == case["fiscal_year"]
            ]
            if len(candidates) != 1:
                return {
                    "id": "apple-fy2026",
                    "status": "skipped: expected one saved Apple FY2026 report",
                }
            document = store.get(candidates[0].document_id)
        except DocumentStoreUnavailableError:
            return {"id": "apple-fy2026", "status": "skipped: report database unavailable"}
        except ModuleNotFoundError as exc:
            if exc.name == "psycopg":
                return {"id": "apple-fy2026", "status": "skipped: PostgreSQL driver not installed"}
            raise
    if document is None:
        return {"id": "apple-fy2026", "status": "skipped: saved report could not be loaded"}
    result = research_profitability([document], case["question"])
    answer = result.reports[0].answer
    checks = {"expected_text": all(text in answer for text in case["expected_text"])}
    pages = sorted({source.page_number for source in result.sources})
    checks["source_pages_valid"] = all(1 <= page <= len(document.pages) for page in pages)
    driver_scope = _driver_scope_check(
        document,
        json.loads((ROOT / "evaluation" / "profitability_driver_scope_case.json").read_text())[
            "case"
        ],
    )
    checks["driver_scope"] = driver_scope["passed"]
    return {
        "id": "apple-fy2026",
        "filename": document.filename,
        "answer": answer,
        "citation_pages": pages,
        "checks": checks,
        "driver_scope": driver_scope,
        "passed": all(checks.values()),
    }


def main() -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--with-model", action="store_true", help="also run optional model-based driver review"
    )
    parser.add_argument(
        "--apple-pdf",
        type=Path,
        help="use this Apple annual-report PDF instead of the saved database copy",
    )
    parser.add_argument(
        "--with-apple-driver-model",
        action="store_true",
        help="run the driver-scope case against the Apple PDF with the configured model",
    )
    args = parser.parse_args()
    dataset = json.loads(DATASET.read_text())
    documents = {
        key: Document(
            document_id=key,
            filename=path.name,
            pages=extract_pdf_pages(path.read_bytes()),
            company_name="Cisco",
            filing_type="10-K",
            fiscal_year="2025",
        )
        for key, relative in dataset["reports"].items()
        for path in [ROOT / relative]
    }
    apple_document = None
    if args.apple_pdf:
        apple_document = Document(
            document_id="apple-fy2026-evaluation",
            filename=args.apple_pdf.name,
            pages=extract_pdf_pages(args.apple_pdf.read_bytes()),
            company_name="Apple",
            filing_type="10-K",
            fiscal_year="2026",
        )
    if args.with_apple_driver_model and apple_document is None:
        parser.error("--with-apple-driver-model requires --apple-pdf")
    cases = [_check_case(case, documents[case["report"]]) for case in dataset["cases"]]
    synthetic = _synthetic_checks()
    saved_report = _saved_apple_case(dataset["optional_saved_reports"][0], document=apple_document)
    model_checks: list[dict[str, Any]] = []
    if args.with_model:
        from app.services.research import add_profitability_driver_analysis

        for document in documents.values():
            base_result = research_profitability(
                [document], "Which operating expenses increased the most?"
            )
            model_result = add_profitability_driver_analysis(
                base_result, [document], "Which operating expenses increased the most?"
            )
            model_checks.append(
                {
                    "filename": document.filename,
                    "method": model_result.method,
                    "answer": model_result.reports[0].answer,
                    "citation_pages": sorted(
                        {source.page_number for source in model_result.sources}
                    ),
                }
            )
    if args.with_apple_driver_model and apple_document is not None:
        from app.services.research import add_profitability_driver_analysis

        scope_case = json.loads(
            (ROOT / "evaluation" / "profitability_driver_scope_case.json").read_text()
        )["case"]
        question = scope_case["question"]
        base_result = research_profitability([apple_document], question)
        model_result = add_profitability_driver_analysis(base_result, [apple_document], question)
        base_sources = {(source.page_number, source.excerpt) for source in base_result.sources}
        driver_sources = [
            source
            for source in model_result.sources
            if (source.page_number, source.excerpt) not in base_sources
        ]
        mda_pages = management_discussion_pages(apple_document)
        driver_pages = sorted({source.page_number for source in driver_sources})
        driver_method = model_result.method.rsplit("; ", 1)[-1]
        quote_verified = "quote-verified driver claims" in driver_method
        source_only_fallback = (
            "verbatim source driver sentences; model draft rejected"
            in model_result.method.casefold()
        )
        normalized_sources = [
            " ".join(source.excerpt.casefold().split()) for source in driver_sources
        ]
        has_actual_change_explanation = any(
            "increased during 2026 compared to 2025" in source and "primarily due to" in source
            for source in normalized_sources
        )
        model_driver_checks = {
            "driver_sources_inside_item_7_mda": not driver_pages
            or all(page in mda_pages for page in driver_pages),
            "risk_factor_page_excluded": not set(scope_case["excluded_pages"]).intersection(
                driver_pages
            ),
            "verified_claim_has_actual_change_explanation": (
                not quote_verified or has_actual_change_explanation
            ),
            "supported_driver_was_verified_or_shown_as_raw_source": bool(
                (quote_verified or source_only_fallback)
                and set(scope_case["expected_driver_pages"]).intersection(driver_pages)
                and has_actual_change_explanation
            ),
            "source_only_fallback_is_labeled_unverified": (
                not source_only_fallback or "model draft rejected" in driver_method
            ),
        }
        model_checks.append(
            {
                "filename": apple_document.filename,
                "case_id": scope_case["id"],
                "method": model_result.method,
                "answer": model_result.reports[0].answer,
                "driver_source_pages": driver_pages,
                "model_claim_quote_verified": quote_verified,
                "source_only_fallback": source_only_fallback,
                "checks": model_driver_checks,
                "passed": all(model_driver_checks.values()),
            }
        )

    report = {
        "created": date.today().isoformat(),
        "dataset": dataset["name"],
        "dataset_status": dataset["status"],
        "cases": cases,
        "synthetic_checks": synthetic,
        "saved_report_check": saved_report,
        "model_checks": model_checks,
        "model_checks_informational": True,
        "passed": all(case["passed"] for case in cases)
        and all(check["passed"] for check in synthetic)
        and saved_report.get("passed", True),
    }
    output = ROOT / "evaluation" / "reports" / f"profitability_workflow_{report['created']}.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Report: {output.relative_to(ROOT)}")
    print(f"Deterministic cases: {sum(item['passed'] for item in cases)}/{len(cases)} passed")
    print(f"Synthetic checks: {sum(item['passed'] for item in synthetic)}/{len(synthetic)} passed")
    print(
        f"Saved Apple report: {saved_report.get('status', 'passed' if saved_report.get('passed') else 'failed')}"
    )
    if model_checks:
        print(f"Model driver checks: {len(model_checks)} run; see report for methods")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
