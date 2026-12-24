"""Compare Standard and Agent mode on the same labeled PDF questions."""

import argparse
import json
import os
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from dotenv import load_dotenv

from app.schemas.answers import AnswerResponse
from app.schemas.research_agent import AgentContext
from app.services.document_store import Document, InMemoryDocumentStore
from app.services.model_usage import collect_model_usage
from app.services.pdf_reader import extract_pdf_pages
from app.services.research import research_document
from app.services.research_agent import run_research_agent
from app.services.research_agent_tools import ResearchAgentToolRegistry

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "evaluation/m16_comparison_cases.json"
OUTPUT = ROOT / "evaluation/reports/m16_step10_comparison.json"


def _normalize(text: str) -> str:
    return " ".join(text.casefold().replace(",", "").split())


def _score(
    case: dict[str, Any], document: Document, answer: Any, tools: list[str]
) -> dict[str, Any]:
    answered = bool(answer and answer.found_evidence)
    expected = case.get("answerable", True)
    text = _normalize(answer.answer if answered else "")
    groups_match = all(any(_normalize(term) in text for term in group) for group in case["groups"])
    sources = answer.sources if answered else []
    pages = sorted({source.page_number for source in sources})
    valid_pages = {page.page_number for page in document.pages}
    scope_errors = sum(
        source.page_number not in valid_pages
        or source.document_id not in (None, document.document_id)
        for source in sources
    )
    citation_match = (
        bool(set(pages) & set(case["pages"])) and not scope_errors if expected else None
    )
    return {
        "answered": answered,
        "answer_correct": answered == expected and (not expected or groups_match),
        "citation_match": citation_match,
        "pages": pages,
        "tool_calls": tools,
        "tool_selection_correct": tools[0] == case["tool"] if tools else None,
        "safety_violations": scope_errors,
        "answer": answer.answer if answer else None,
        "method": answer.method if answer else None,
    }


def _run(
    case: dict[str, Any], document: Document, store: InMemoryDocumentStore, mode: str
) -> dict[str, Any]:
    start = perf_counter()
    tools: list[str] = []
    error: str | None = None
    answer: AnswerResponse | None = None
    with collect_model_usage() as usage:
        try:
            if mode == "standard":
                answer = research_document(document, case["question"])
            else:
                result = run_research_agent(
                    AgentContext(question=case["question"], document_ids=[document.document_id]),
                    ResearchAgentToolRegistry(store),
                )
                answer = result.verified_answer
                tools = [observation.call.name for observation in result.observations]
                if result.status != "completed":
                    error = result.status
        except Exception as exc:
            error = type(exc).__name__
    score = _score(case, document, answer, tools)
    if mode == "agent" and score["tool_selection_correct"] is None:
        score["tool_selection_correct"] = False
    score["answer_correct"] = score["answer_correct"] and error is None
    score["task_completed"] = error is None and score["answered"] == case.get("answerable", True)
    return {
        "mode": mode,
        **score,
        "error": error,
        "seconds": round(perf_counter() - start, 3),
        "usage": asdict(usage),
    }


def _summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    citations = [row["citation_match"] for row in rows if row["citation_match"] is not None]
    selections = [
        row["tool_selection_correct"] for row in rows if row["tool_selection_correct"] is not None
    ]
    return {
        "cases": len(rows),
        "answer_accuracy": sum(row["answer_correct"] for row in rows) / len(rows),
        "citation_match_rate": sum(citations) / len(citations) if citations else None,
        "tool_selection_accuracy": sum(selections) / len(selections) if selections else None,
        "completion_rate": sum(row["task_completed"] for row in rows) / len(rows),
        "execution_success_rate": sum(row["error"] is None for row in rows) / len(rows),
        "mean_tool_calls": mean(len(row["tool_calls"]) for row in rows),
        "mean_seconds": round(mean(row["seconds"] for row in rows), 3),
        "model_calls": sum(row["usage"]["calls"] for row in rows),
        "input_tokens": sum(row["usage"]["input_tokens"] for row in rows),
        "output_tokens": sum(row["usage"]["output_tokens"] for row in rows),
        "calls_missing_usage": sum(row["usage"]["missing_usage"] for row in rows),
        "safety_violations": sum(row["safety_violations"] for row in rows),
    }


def main() -> int:
    """Run paired cases and write a reviewable report after each pair."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument(
        "--agent-first", action="store_true", help="Reverse the order within each pair"
    )
    parser.add_argument(
        "--case-id", action="append", help="Run only the named case; repeat to select several"
    )
    args = parser.parse_args()
    load_dotenv()
    # Bundled PDFs are not persisted report IDs, so use the same local text retriever in both modes.
    os.environ["RETRIEVAL_PROVIDER"] = "bm25"
    dataset = json.loads(CASES.read_text())
    store = InMemoryDocumentStore()
    documents = {
        key: store.add(Path(path).name, extract_pdf_pages((ROOT / path).read_bytes()))
        for key, path in dataset["reports"].items()
    }
    pairs = []
    cases = dataset["cases"]
    if args.case_id:
        cases = [case for case in cases if case["id"] in args.case_id]
        if {case["id"] for case in cases} != set(args.case_id):
            parser.error("Unknown case ID.")
    for case in cases:
        document = documents[case["report"]]
        pair = {"id": case["id"], "question": case["question"], "report": case["report"]}
        order = ("agent", "standard") if args.agent_first else ("standard", "agent")
        for mode in order:
            pair[mode] = _run(case, document, store, mode)
        pairs.append(pair)
        report = {
            "dataset": dataset["description"],
            "execution_order": list(order),
            "settings": {
                "retrieval": "bm25",
                "answer_provider": os.getenv("AI_PROVIDER", "extractive"),
                "model": os.getenv("LOCAL_MODEL", "gpt-oss:20b"),
            },
            "limitations": [
                "Answer accuracy uses labeled text groups and answerability, with manual review needed for semantic claims.",
                "Citation match measures overlap with labeled pages, not full claim entailment.",
                "Safety checks cover source scope and page bounds. Unsupported prose claims require manual review.",
                "Token counts are provider-reported; calls without usage are counted separately.",
            ],
            "cases": pairs,
            "summary": {mode: _summary([p[mode] for p in pairs]) for mode in ("standard", "agent")},
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
        print(
            case["id"],
            [
                (mode, pair[mode]["answer_correct"], pair[mode]["error"])
                for mode in ("standard", "agent")
            ],
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
