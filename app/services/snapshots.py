"""Portable research records with explicit source versions and offline replay."""

import os
from datetime import datetime, timezone
from hashlib import sha256
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, Field

from app.schemas.answers import AnswerResponse, ResearchResponse
from app.schemas.research_agent import AgentContext
from app.schemas.research_workflow import ResearchAnswerResponse
from app.services.document_store import Document, DocumentStore
from app.services.progress import announce
from app.services.reconciliation import Reconciliation, reconcile
from app.services.research import research_document, research_reports


class RunRequest(BaseModel):
    """Select one or more reports for an auditable question."""

    document_ids: list[str] = Field(min_length=1, max_length=5)
    question: str = Field(min_length=3, max_length=1000)
    mode: Literal["standard", "agent"] = "standard"


class FilingRecord(BaseModel):
    """Identify the exact filing used and retain its arithmetic checks."""

    document_id: str
    filename: str
    company_name: str | None
    filing_type: str | None
    fiscal_year: str | None
    sha256: str | None
    checks: list[Reconciliation]


class Snapshot(BaseModel):
    """A portable record of one completed research request."""

    version: Literal[1]
    id: str
    created: datetime
    question: str
    mode: Literal["standard", "agent"] = "standard"
    settings: dict[str, str]
    filings: list[FilingRecord] = Field(min_length=1, max_length=5)
    result: ResearchResponse | ResearchAnswerResponse
    steps: list[str]
    feedback: str = Field(default="", max_length=2000)


def pdf_hash(store: DocumentStore, key: str) -> str | None:
    """Hash the original bytes, including any revision to the PDF."""
    pdf = store.get_pdf(key)
    return sha256(pdf[1]).hexdigest() if pdf else None


def capture(
    store: DocumentStore,
    documents: list[Document],
    question: str,
    mode: Literal["standard", "agent"] = "standard",
) -> Snapshot:
    """Run the same research services once and attach their input versions."""
    provider = os.getenv("AI_PROVIDER", "extractive").strip().lower()
    retrieval = os.getenv("RETRIEVAL_PROVIDER", "bm25").strip().lower()
    settings = {"provider": provider, "retrieval": retrieval}
    if provider in ("local", "openai"):
        from app.services.answer_generator import DEFAULT_LOCAL_MODEL, DEFAULT_OPENAI_MODEL

        settings["model"] = (
            os.getenv("LOCAL_MODEL", DEFAULT_LOCAL_MODEL)
            if provider == "local"
            else os.getenv("OPENAI_MODEL", DEFAULT_OPENAI_MODEL)
        )
    elif provider == "vertex":
        settings["model"] = os.getenv("VERTEX_MODEL", "")
    if retrieval in ("vector", "hybrid"):
        settings["embedding"] = os.getenv("LOCAL_EMBEDDING_MODEL", "nomic-embed-text")
    announce("Fingerprinting PDFs and reconciling statements")
    filings = [
        FilingRecord(
            document_id=d.document_id,
            filename=d.filename,
            company_name=d.company_name,
            filing_type=d.filing_type,
            fiscal_year=d.fiscal_year,
            sha256=pdf_hash(store, d.document_id),
            checks=reconcile(d),
        )
        for d in documents
    ]
    agent_steps: list[str] = []
    if mode == "agent" and len(documents) != 1:
        raise ValueError("Agent research currently supports exactly one report.")
    if mode == "agent":
        from app.schemas.research_workflow import ResearchAnswerResponse, WorkflowTraceEntry
        from app.services.research_agent import run_research_agent
        from app.services.research_agent_tools import ResearchAgentToolRegistry

        announce("Starting the research agent")
        agent = run_research_agent(
            AgentContext(question=question, document_ids=[documents[0].document_id]),
            ResearchAgentToolRegistry(store),
        )
        verified = agent.verified_answer or AnswerResponse(
            answer="The agent could not produce a verified answer.",
            found_evidence=False,
            sources=[],
            method="agent verification unavailable",
        )
        trace = [
            WorkflowTraceEntry(
                stage="retrieval",
                decision="continue" if agent.observations else "stop",
                evidence_pages=sorted(
                    {s.page_number for o in agent.observations for s in o.result.sources}
                ),
                reason="Agent tools: "
                + (", ".join(o.call.name for o in agent.observations) or "none"),
            ),
            WorkflowTraceEntry(
                stage="verification",
                decision="accept" if verified.found_evidence else "reject",
                evidence_pages=[s.page_number for s in verified.sources],
                reason=verified.method,
            ),
        ]
        if any(o.call.name == "analyze_profitability" for o in agent.observations):
            trace.insert(
                1,
                WorkflowTraceEntry(
                    stage="financial_analysis",
                    decision="accept",
                    evidence_pages=sorted({s.page_number for s in verified.sources}),
                    reason="Agent selected the deterministic profitability-analysis tool.",
                ),
            )
        result: ResearchResponse | ResearchAnswerResponse = (
            agent.workflow_result.model_copy(update={"trace": trace})
            if agent.workflow_result is not None
            else ResearchAnswerResponse.model_validate(
                {
                    **verified.model_dump(),
                    "status": "accepted" if verified.found_evidence else "rejected",
                    "trace": trace,
                }
            )
        )
        agent_steps = [f"Agent turns: {agent.turns}", f"Tool failures: {len(agent.failures)}"]
    else:
        announce("Analyzing the selected reports")
        result = (
            research_document(documents[0], question)
            if len(documents) == 1
            else research_reports(documents, question)
        )
    announce("Preparing the answer and source record")
    steps = [f"{d.filename} · {len(d.checks)} reconciliation outcomes" for d in filings]
    if mode == "agent":
        steps.extend(agent_steps)
    if isinstance(result, ResearchResponse):
        steps.extend(
            f"{r.filename} · {r.method} · evidence pages {sorted({s.page_number for s in r.sources})}"
            for r in result.reports
        )
    steps.append(result.method)
    return Snapshot(
        version=1,
        id=uuid4().hex,
        created=datetime.now(timezone.utc),
        question=question,
        mode=mode,
        settings=settings,
        filings=filings,
        result=result,
        steps=steps,
    )


def replay(snapshot: Snapshot) -> list[str]:
    """Recompute saved changes from printed operands without executing formula text."""
    from decimal import Decimal, InvalidOperation

    from app.services.profitability_research import _decimal_value

    reports = (
        snapshot.result.reports
        if isinstance(snapshot.result, ResearchResponse)
        else [snapshot.result]
    )
    messages = []
    for report in reports:
        if not report.statement:
            continue
        for trend in report.statement.trends:
            for index, calc in enumerate((trend.calculation, trend.relative_calculation)):
                if calc is None:
                    continue
                label = f"{calc.inputs[0].source.filename} · {trend.metric} · {calc.result_unit}"
                a, b = (_decimal_value(item.raw_value) for item in calc.inputs[:2])
                if (
                    a is None
                    or b is None
                    or not a.is_finite()
                    or not b.is_finite()
                    or (index and not a)
                    or len(calc.inputs) != 2
                ):
                    messages.append(f"{label} · invalid inputs")
                    continue
                try:
                    value = abs(b - a) / abs(a) * 100 if index else b - a
                    valid = value == Decimal(calc.result_value)
                except InvalidOperation:
                    valid = False
                messages.append(label + (" · reproduced" if valid else " · discrepancy"))
    return messages
