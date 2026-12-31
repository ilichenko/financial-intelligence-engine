"""Compare four research architectures using the same labeled development questions."""

import argparse
import json
import os
import re
import resource
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.schemas.answers import AnswerResponse
from app.schemas.research_agent import AgentContext
from app.schemas.research_workflow import ResearchAnswerResponse
from app.services.document_store import InMemoryDocumentStore
from app.services.model_usage import collect_model_usage
from app.services.pdf_reader import extract_pdf_pages
from app.services.research import research_document
from app.services.research_agent import run_research_agent
from app.services.research_agent_tools import ResearchAgentToolRegistry
from app.services.research_checkpoints import build_checkpoint_graph, excerpt_on_page
from app.services.research_graph_agent import run_graph_agent
from scripts.evaluate_agent_comparison import CASES, ROOT, _score, _summary

MODES = ("standard", "agent", "graph_agent", "multi_agent")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case-id", action="append")
    parser.add_argument("--mode", choices=MODES, action="append")
    parser.add_argument(
        "--output", type=Path, default=ROOT / "evaluation/reports/graph_comparison.json"
    )
    args = parser.parse_args()
    load_dotenv()
    os.environ["RETRIEVAL_PROVIDER"] = "bm25"
    dataset = json.loads(CASES.read_text())
    selected_reports = {
        case["report"]
        for case in dataset["cases"]
        if not args.case_id or case["id"] in args.case_id
    }
    store = InMemoryDocumentStore()
    documents = {
        key: store.add(Path(path).name, extract_pdf_pages((ROOT / path).read_bytes()))
        for key, path in dataset["reports"].items()
        if key in selected_reports
    }
    rows = []
    cases = [case for case in dataset["cases"] if not args.case_id or case["id"] in args.case_id]
    modes = tuple(args.mode or MODES)
    for index, case in enumerate(cases):
        document = documents[case["report"]]
        for mode in modes[index % len(modes) :] + modes[: index % len(modes)]:
            start = perf_counter()
            tools: list[str] = []
            error: str | None = None
            answer: AnswerResponse | None = None
            history = []
            with collect_model_usage() as usage:
                try:
                    context = AgentContext(
                        question=case["question"], document_ids=[document.document_id]
                    )
                    if mode == "standard":
                        answer = research_document(document, case["question"])
                    elif mode in ("agent", "graph_agent"):
                        runner = run_research_agent if mode == "agent" else run_graph_agent
                        result = runner(context, ResearchAgentToolRegistry(store))
                        answer = result.verified_answer
                        tools = [item.call.name for item in result.observations]
                        if result.status != "completed":
                            error = result.status
                    else:
                        graph = build_checkpoint_graph(store, InMemorySaver())
                        config: RunnableConfig = {"configurable": {"thread_id": str(uuid4())}}
                        graph.invoke(
                            {
                                "document_id": document.document_id,
                                "question": case["question"],
                                "request_review": True,
                                "generate_answer": True,
                            },
                            config,
                        )
                        graph.invoke(
                            Command(resume={"approved": True, "reason": "Benchmark review policy"}),
                            config,
                        )
                        values = graph.get_state(config).values
                        history = values.get("supervisor_history", [])
                        if values.get("answer_result"):
                            answer = ResearchAnswerResponse.model_validate(values["answer_result"])
                        elif values.get("outcome") != "unresolved":
                            error = str(values.get("answer_error", "No answer returned"))
                except Exception as exc:
                    error = type(exc).__name__
            score = _score(case, document, answer, tools)
            score["answer_correct"] = score["answer_correct"] and error is None
            score["task_completed"] = error is None and score["answered"] == case.get(
                "answerable", True
            )
            statement = getattr(answer, "statement", None)
            quotations = re.findall("“(.*?)”", answer.answer if answer else "", re.S)
            cited_pages = [
                page.text for page in document.pages if page.page_number in score["pages"]
            ]
            unmatched_quotes = sum(
                not any(excerpt_on_page(quote, page) for page in cited_pages)
                for quote in quotations
            )
            row = {
                "id": case["id"],
                "mode": mode,
                **score,
                "error": error,
                "seconds": round(perf_counter() - start, 3),
                "usage": asdict(usage),
                "supervisor_history": history,
                "quoted_passages": len(quotations),
                "unmatched_quoted_passages": unmatched_quotes,
                "rejected_claims": sum(c.status == "unsupported" for c in statement.claims)
                if statement
                else None,
                "process_peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            }
            rows.append(row)
            report = {
                "dataset": dataset["description"],
                "model": os.getenv("LOCAL_MODEL"),
                "retrieval": "bm25",
                "cases": rows,
                "summary": {
                    m: _summary([r for r in rows if r["mode"] == m])
                    for m in MODES
                    if any(r["mode"] == m for r in rows)
                },
            }
            args.output.write_text(json.dumps(report, indent=2) + "\n")
            print(case["id"], mode, row["answer_correct"], error, row["seconds"], flush=True)


if __name__ == "__main__":
    main()
