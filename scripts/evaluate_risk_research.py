"""Evaluate quote-verified risk answers against labeled annual-report pages."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
from datetime import date
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from app.services.document_store import Document, DocumentStoreUnavailableError
from app.services.pdf_reader import extract_pdf_pages

ROOT = Path(__file__).resolve().parents[1]
DATASET = ROOT / "evaluation" / "risk_research_cases.json"


def _normalize(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def _load_apple() -> Document | None:
    if not os.getenv("DATABASE_URL"):
        return None
    try:
        from app.services.postgres_document_store import PostgresDocumentStore

        store = PostgresDocumentStore(os.environ["DATABASE_URL"])
        reports = [
            report
            for report in store.list_documents()
            if (report.company_name or "").casefold() == "apple" and report.fiscal_year == "2026"
        ]
        if len(reports) != 1:
            return None
        return store.get(reports[0].document_id)
    except DocumentStoreUnavailableError:
        return None


def _evaluate_case(case: dict[str, Any], document: Document) -> dict[str, Any]:
    from app.services.answer_generator import AnswerGenerationError
    from app.services.research import answer_for_document, risk_sources

    retrieved = risk_sources(document, case["question"], limit=7)
    retrieved_pages = list(dict.fromkeys(source.page_number for source in retrieved))
    try:
        result = answer_for_document(document, case["question"])
    except AnswerGenerationError as exc:
        # A malformed or unavailable model response is an evaluation failure for
        # this case, not a reason to discard results from every later case.
        return {
            "id": case["id"],
            "filename": document.filename,
            "question": case["question"],
            "answer": None,
            "method": "generation error",
            "generation_error": str(exc),
            "model_draft_quote_verified": False,
            "retrieved_pages": retrieved_pages,
            "citation_pages": [],
            "risk_checks": [],
            "checks": {
                "answer_has_verified_source_support": False,
                "verbatim_fallback_quotes_match_cited_pages": False,
                "acceptable_page_retrieved": bool(
                    set(case["acceptable_citation_pages"]) & set(retrieved_pages)
                ),
                "acceptable_page_cited": False,
                "citations_are_labeled_supporting_pages": False,
                "all_labeled_risks_mentioned_and_supported": False,
                "retrieved_pages_within_pdf": all(
                    1 <= page <= len(document.pages) for page in retrieved_pages
                ),
            },
            "passed": False,
        }
    answer = _normalize(result.answer)
    cited_pages = (
        sorted({source.page_number for source in result.sources}) if result.found_evidence else []
    )
    model_draft_quote_verified = "claim verification failed" not in result.method
    page_text = {page.page_number: _normalize(page.text) for page in document.pages}
    fallback_used = "verbatim risk statements shown" in result.method
    quoted_sentences = re.findall(r"“(.+?)”", result.answer, flags=re.DOTALL)
    fallback_quotes_match_citations = (
        not fallback_used
        or bool(quoted_sentences)
        and all(
            any(_normalize(quote) in page_text.get(page, "") for page in cited_pages)
            for quote in quoted_sentences
        )
    )
    risks = []
    for risk in case["expected_risks"]:
        answer_matches = any(_normalize(term) in answer for term in risk["answer_terms"])
        cited_support = [
            page
            for page in cited_pages
            if page in case["acceptable_citation_pages"]
            and any(_normalize(term) in page_text.get(page, "") for term in risk["evidence_terms"])
        ]
        risks.append(
            {
                "name": risk["name"],
                "mentioned_in_answer": answer_matches,
                "supported_by_cited_page": bool(cited_support),
                "supporting_pages": cited_support,
            }
        )

    checks = {
        "answer_has_verified_source_support": result.found_evidence,
        "verbatim_fallback_quotes_match_cited_pages": fallback_quotes_match_citations,
        "acceptable_page_retrieved": bool(
            set(case["acceptable_citation_pages"]) & set(retrieved_pages)
        ),
        "acceptable_page_cited": bool(set(case["acceptable_citation_pages"]) & set(cited_pages)),
        "citations_are_labeled_supporting_pages": bool(cited_pages)
        and set(cited_pages).issubset(case["acceptable_citation_pages"]),
        "all_labeled_risks_mentioned_and_supported": all(
            risk["mentioned_in_answer"] and risk["supported_by_cited_page"] for risk in risks
        ),
        "retrieved_pages_within_pdf": all(
            1 <= page <= len(document.pages) for page in retrieved_pages
        ),
    }
    return {
        "id": case["id"],
        "filename": document.filename,
        "question": case["question"],
        "answer": result.answer,
        "method": result.method,
        "model_draft_quote_verified": model_draft_quote_verified,
        "retrieved_pages": retrieved_pages,
        "citation_pages": cited_pages,
        "risk_checks": risks,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    args = parser.parse_args()
    load_dotenv()
    logging.disable(logging.CRITICAL)
    dataset = json.loads(args.dataset.read_text())
    documents = {}
    for key, relative in dataset["reports"].items():
        path = ROOT / relative
        company = {
            "cisco": "Cisco",
            "nvidia": "NVIDIA",
            "amd": "AMD",
            "oracle": "Oracle",
            "qualcomm": "Qualcomm",
        }[key]
        documents[key] = Document(
            document_id=key,
            filename=path.name,
            pages=extract_pdf_pages(path.read_bytes()),
            company_name=company,
            filing_type="10-K",
            fiscal_year="2025",
        )
    apple = _load_apple()
    if apple is not None:
        documents["apple_fy2026"] = apple

    cases = []
    skipped = []
    for case in dataset["cases"]:
        document = documents.get(case["report"])
        if document is None:
            skipped.append({"id": case["id"], "reason": "saved Apple FY2026 report unavailable"})
        else:
            cases.append(_evaluate_case(case, document))

    report = {
        "created": date.today().isoformat(),
        "dataset": dataset["name"],
        "dataset_status": dataset["status"],
        "cases": cases,
        "skipped": skipped,
        "passed": bool(cases) and not skipped and all(case["passed"] for case in cases),
    }
    report_suffix = "holdout_" if "holdout" in dataset["name"] else ""
    output = (
        ROOT / "evaluation" / "reports" / f"risk_research_{report_suffix}{report['created']}.json"
    )
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Report: {output.relative_to(ROOT)}")
    for case in cases:
        print(
            f"{case['id']}: {'PASS' if case['passed'] else 'FAIL'}; "
            f"retrieved={case['retrieved_pages']}; citations={case['citation_pages']}; "
            f"method={case['method']}"
        )
    for case in skipped:
        print(f"{case['id']}: SKIPPED ({case['reason']})")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
