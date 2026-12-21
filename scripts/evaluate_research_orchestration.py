"""Evaluate the research coordinator's answer, abstention, and conflict paths."""

import json
from datetime import date
from pathlib import Path
from typing import Any

from app.schemas.answers import AnswerResponse, SourceExcerpt
from app.schemas.research_workflow import ResearchContext
from app.services.document_store import Document
from app.services.financial_table_parser import PositionedYearTable
from app.services.pdf_reader import PageText
from app.services.research_workflow import run_report_research

ROOT = Path(__file__).resolve().parents[1]


def _evaluate_case(
    case_id: str,
    retrieved: list[SourceExcerpt],
    answer: AnswerResponse,
    expected_status: str,
    expected_decisions: list[str],
    answerer_should_run: bool,
) -> dict[str, Any]:
    document = Document(
        document_id=case_id,
        filename=f"{case_id}.pdf",
        pages=[PageText(page_number=1, text="Synthetic evaluation page.")],
    )
    answerer_calls = 0

    def answer_question(
        _question: str,
        _sources: list[SourceExcerpt],
        _tables: list[PositionedYearTable],
    ) -> AnswerResponse:
        nonlocal answerer_calls
        answerer_calls += 1
        return answer

    result = run_report_research(
        document,
        ResearchContext(question="What does the report say?", document_ids=[case_id]),
        retrieve_evidence=lambda: retrieved,
        answer_question=answer_question,
    )
    decisions = [entry.decision for entry in result.trace]
    checks = {
        "expected_status": result.status == expected_status,
        "expected_trace_decisions": decisions == expected_decisions,
        "answerer_called_as_expected": bool(answerer_calls) == answerer_should_run,
    }
    return {
        "id": case_id,
        "status": result.status,
        "trace": [entry.model_dump(mode="json") for entry in result.trace],
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> int:
    source = SourceExcerpt(page_number=1, excerpt="Net sales were $100 million.")
    cases = [
        _evaluate_case(
            "answerable-evidence",
            [source],
            AnswerResponse(
                answer="Net sales were $100 million.",
                found_evidence=True,
                sources=[source],
                method="deterministic table answer",
            ),
            "accepted",
            ["continue", "continue", "accept"],
            True,
        ),
        _evaluate_case(
            "missing-evidence",
            [],
            AnswerResponse(
                answer="This answer should be skipped because retrieval is empty.",
                found_evidence=True,
                sources=[source],
                method="must not be called",
            ),
            "rejected",
            ["stop", "skip", "reject"],
            False,
        ),
        _evaluate_case(
            "conflicting-table-evidence",
            [source],
            AnswerResponse(
                answer="The retrieved tables report conflicting net sales values.",
                found_evidence=True,
                sources=[source],
                method="conflicting table evidence",
            ),
            "partial",
            ["continue", "continue", "partial"],
            True,
        ),
    ]
    report = {
        "created": date.today().isoformat(),
        "evaluation": "plain-python research orchestration control flow",
        "cases": cases,
        "passed": all(case["passed"] for case in cases),
    }
    output = ROOT / "evaluation" / "reports" / f"research_orchestration_{report['created']}.json"
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(f"Report: {output.relative_to(ROOT)}")
    print(f"Orchestration cases: {sum(case['passed'] for case in cases)}/{len(cases)} passed")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
