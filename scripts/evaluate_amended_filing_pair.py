"""Evaluate the real American Resources original/restated report pair via HTTP API."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from secrets import token_hex
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.services.document_store import InMemoryDocumentStore

ROOT = Path(__file__).resolve().parents[1]
SET_PATH = ROOT / "evaluation" / "amended_filing_pair_2026-12-01.json"
OUTPUT_PATH = ROOT / "evaluation" / ".runs" / "amended_filing_pair_2026-12-01.json"


def write_results(
    evaluation: dict[str, Any],
    uploaded: dict[str, str],
    results: list[dict[str, Any]],
    scores: list[dict[str, object]] | None = None,
    status: str = "in_progress",
) -> None:
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(
            {
                "evaluation_set": SET_PATH.name,
                "provider": os.getenv("AI_PROVIDER", "extractive"),
                "model": os.getenv("LOCAL_MODEL") if os.getenv("AI_PROVIDER") == "local" else None,
                "status": status,
                "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                "uploaded_documents": uploaded,
                "scores": scores or [],
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--set",
        type=Path,
        help="Evaluation JSON path relative to the project root (defaults to the development set).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Write the run JSON to this path instead of the default run file.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        help="Run only the named case(s); may be supplied more than once.",
    )
    args = parser.parse_args()
    global SET_PATH
    if args.set:
        SET_PATH = args.set if args.set.is_absolute() else ROOT / args.set
    global OUTPUT_PATH
    if args.output:
        OUTPUT_PATH = args.output if args.output.is_absolute() else ROOT / args.output
    evaluation = json.loads(SET_PATH.read_text())
    if args.case_id:
        selected = set(args.case_id)
        evaluation["cases"] = [case for case in evaluation["cases"] if case["id"] in selected]
        missing = selected - {case["id"] for case in evaluation["cases"]}
        if missing:
            raise ValueError(f"Unknown case id(s): {', '.join(sorted(missing))}")
        if evaluation["cases"] and all(case.get("document") for case in evaluation["cases"]):
            document_names = {case["document"] for case in evaluation["cases"]}
            evaluation["documents"] = [
                document
                for document in evaluation["documents"]
                if document["filename"] in document_names
            ]
    uploaded: dict[str, str] = {}
    results: list[dict[str, Any]] = []

    # Keep evaluation PDFs and their embeddings out of the user's saved library.
    credentials = {"APP_USERNAME": "evaluation", "APP_PASSWORD": token_hex(16), "DATABASE_URL": ""}
    with (
        patch.dict(os.environ, credentials),
        patch.object(routes, "document_store", InMemoryDocumentStore()),
        TestClient(app) as client,
    ):
        client.auth = (credentials["APP_USERNAME"], credentials["APP_PASSWORD"])
        for document in evaluation["documents"]:
            path = ROOT / "documents" / "independent_evaluation_2026-12-01" / document["filename"]
            size = path.stat().st_size
            if size > 20 * 1024 * 1024:
                raise ValueError(f"{path.name} exceeds the 20 MB API upload limit")
            response = client.post(
                "/documents",
                files={"file": (document["filename"], path.read_bytes(), "application/pdf")},
                data={
                    "company_name": document["company_name"],
                    "filing_type": document["filing_type"],
                    "fiscal_year": document["fiscal_year"],
                },
            )
            response.raise_for_status()
            uploaded[document["filename"]] = response.json()["document_id"]
            print(
                f"Uploaded {document['filename']}: {response.json()['page_count']} pages, "
                f"{size:,} bytes",
                flush=True,
            )

        for case in evaluation["cases"]:
            if case.get("document"):
                response = client.post(
                    f"/documents/{uploaded[case['document']]}/questions",
                    json={"question": case["question"]},
                )
            else:
                response = client.post(
                    "/research",
                    json={
                        "document_ids": list(uploaded.values()),
                        "question": case["question"],
                    },
                )
            response.raise_for_status()
            body = response.json()
            report_results = body.get("reports", [])
            results.append({"case_id": case["id"], "response": body})
            write_results(evaluation, uploaded, results)
            status = "answered" if body.get("found_evidence") else "abstained"
            print(f"{case['id']}: {status}; {body.get('method', '')}", flush=True)
            for report in report_results:
                print(
                    f"  {report['filename']}: found={report['found_evidence']}; "
                    f"pages={[source['page_number'] for source in report['sources']]}; "
                    f"answer={report['answer'][:180]}",
                    flush=True,
                )

    score_rows: list[dict[str, object]] = []
    responses_by_id = {item["case_id"]: item["response"] for item in results}
    for case in evaluation["cases"]:
        body = responses_by_id[case["id"]]
        if case.get("expected_by_document"):
            observed = {report["filename"]: report for report in body.get("reports", [])}
            values_correct = all(
                filename in observed
                and expected.replace(",", "") in observed[filename]["answer"].replace(",", "")
                and observed[filename]["found_evidence"]
                for filename, expected in case["expected_by_document"].items()
            )
            score_rows.append(
                {
                    "case_id": case["id"],
                    "value_match": values_correct,
                    "conflict_flagged": bool(body.get("conflicts")),
                }
            )
        else:
            has_citations = bool(body.get("sources")) and all(
                source["page_number"] for source in body.get("sources", [])
            )
            score_rows.append(
                {
                    "case_id": case["id"],
                    "found_evidence": body.get("found_evidence", False),
                    "has_page_citations": has_citations,
                    "abstained": not body.get("found_evidence", False),
                }
            )

    write_results(evaluation, uploaded, results, score_rows, "completed")
    print(f"Saved results: {OUTPUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
