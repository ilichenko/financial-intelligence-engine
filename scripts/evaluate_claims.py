"""Score frozen filing labels and retain individual retrieval and answer failures."""

import json
import os
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter

from app.services.document_store import Document
from app.services.knowledge_graph import build_research_graph
from app.services.pdf_reader import extract_pdf_pages
from app.services.profitability_research import _decimal_value
from app.services.question_answering import RetrievalProviderError, retrieve_sources
from app.services.reconciliation import reconcile
from app.services.table_answering import _positioned_year_table_answer


def main() -> None:
    """Compare four page ranking strategies using the same table answerer."""
    labels = Path("evaluation/claims_cases.json").read_bytes()
    dataset = json.loads(labels)
    year = dataset["year"]
    rows = []
    os.environ.update(
        DATABASE_URL="",
        LOCAL_EMBEDDING_MODEL="nomic-embed-text",
        OLLAMA_BASE_URL="http://localhost:11434",
    )
    for ticker in sorted({c["issuer"] for c in dataset["cases"]}):
        path = Path(f"documents/validation/m15/fie13-NASDAQ_{ticker}.pdf")
        data = path.read_bytes()
        doc = Document(ticker, path.name, extract_pdf_pages(data), company_name=ticker)
        graph = build_research_graph([doc])
        checks = [c for c in reconcile(doc) if c.period == year]
        tables = [t for p in doc.pages for t in p.year_tables]
        for case in dataset["cases"]:
            if case["issuer"] != ticker:
                continue
            metric = case["metric"]
            q = f"What was {metric} in fiscal {year}?"
            linked = {
                graph.nodes[e.target_id].properties["page_number"]
                for e in graph.edges
                if e.relation == "supported_by"
                and graph.nodes[e.source_id].properties.get("metric") == metric
                and graph.nodes[e.source_id].properties.get("period_label") == year
            }
            for mode in ("bm25", "hybrid", "reranked", "graph"):
                start = perf_counter()
                os.environ["RETRIEVAL_PROVIDER"] = "bm25" if mode == "bm25" else "hybrid"
                row = {
                    "case": case,
                    "mode": mode,
                    "sha256": sha256(data).hexdigest(),
                    "reconciliation": checks[case["check"]].outcome if checks else "unavailable",
                }
                try:
                    sources = retrieve_sources(doc, q, limit=15)
                    if mode == "reranked":
                        sources.sort(
                            key=lambda s: (metric not in s.excerpt.lower(), year not in s.excerpt)
                        )
                    if mode == "graph":
                        sources.sort(key=lambda s: s.page_number not in linked)
                    pages = [s.page_number for s in sources[:3]]
                    answer = _positioned_year_table_answer(q, sources[:3], tables)
                    facts = answer.financial_facts if answer else []
                    citations = [s.page_number for s in answer.sources] if answer else []
                    valid = any(
                        f.metric == metric
                        and f.fiscal_year == year
                        and f.unit == dataset["unit"]
                        and _decimal_value(f.raw_value) == case["value"]
                        and f.page_number == case["page"]
                        for f in facts
                    )
                    row.update(
                        pages=pages,
                        rank=pages.index(case["page"]) + 1 if case["page"] in pages else 0,
                        citations=citations,
                        answer=answer.answer if answer else None,
                        correct=valid and case["page"] in citations,
                    )
                except RetrievalProviderError as exc:
                    row.update(error=str(exc), correct=False)
                row["seconds"] = round(perf_counter() - start, 3)
                rows.append(row)
                print(ticker, metric, mode, row.get("rank"), row["correct"], flush=True)
    Path(sys.argv[1]).write_text(
        json.dumps(
            {
                "version": 1,
                "labels_hash": sha256(labels).hexdigest(),
                "embedding": "nomic-embed-text",
                "k": 3,
                "generator": "deterministic table lookup",
                "rows": rows,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
