"""Coordinate the existing stages for a single-report research question."""

import logging
from collections.abc import Callable
from uuid import uuid4

from app.schemas.answers import AnswerResponse, SourceExcerpt
from app.schemas.research_workflow import (
    ResearchContext,
    VerificationResult,
    VerificationStatus,
    WorkflowDecision,
    WorkflowTraceEntry,
)
from app.services.answer_validation import ABSTENTION
from app.services.document_store import Document
from app.services.financial_table_parser import PositionedYearTable
from app.services.progress import announce

logger = logging.getLogger(__name__)


def log_research_trace(run_id: str, document_id: str, trace: list[WorkflowTraceEntry]) -> None:
    """Record stage decisions and page references without logging the PDF text."""
    for entry in trace:
        logger.info(
            "research_trace run_id=%s report_id=%s stage=%s decision=%s "
            "evidence_pages=%s reason=%s",
            run_id,
            document_id,
            entry.stage,
            entry.decision,
            entry.evidence_pages,
            entry.reason,
        )


def run_report_research(
    document: Document,
    context: ResearchContext,
    *,
    retrieve_evidence: Callable[[], list[SourceExcerpt]],
    answer_question: Callable[
        [str, list[SourceExcerpt], list[PositionedYearTable]], AnswerResponse
    ],
) -> VerificationResult:
    """Retrieve evidence, answer from it, and return a typed outcome.

    Tables were parsed during upload. Existing answer handlers select relevant
    rows, draft when needed, and validate model claims before returning. No
    evidence stops before drafting; any model repair remains bounded in its provider.
    """
    if document.document_id not in context.document_ids:
        raise ValueError("The research context does not include this report.")

    run_id = uuid4().hex[:12]
    trace: list[WorkflowTraceEntry] = []
    try:
        original_sources = retrieve_evidence()
    except Exception as exc:
        trace.append(
            WorkflowTraceEntry(
                stage="retrieval",
                decision="stop",
                reason=f"Retrieval failed ({type(exc).__name__}); workflow stopped.",
            )
        )
        log_research_trace(run_id, document.document_id, trace)
        raise

    evidence_pages = list(dict.fromkeys(source.page_number for source in original_sources))
    if not original_sources:
        trace.extend(
            [
                WorkflowTraceEntry(
                    stage="retrieval",
                    decision="stop",
                    reason="No evidence was retrieved.",
                ),
                WorkflowTraceEntry(
                    stage="answer",
                    decision="skip",
                    reason="Drafting was skipped because retrieval returned no evidence.",
                ),
            ]
        )
        response = AnswerResponse(
            answer=ABSTENTION,
            found_evidence=False,
            sources=[],
            method="No matching report evidence; answer drafting stopped.",
        )
        trace.append(
            WorkflowTraceEntry(
                stage="verification",
                decision="reject",
                reason="No evidence was available to verify an answer.",
            )
        )
        log_research_trace(run_id, document.document_id, trace)
        return VerificationResult(
            status="rejected",
            run_id=run_id,
            response=response,
            issues=["No evidence was retrieved, so answer generation was skipped."],
            trace=trace,
        )

    trace.append(
        WorkflowTraceEntry(
            stage="retrieval",
            decision="continue",
            evidence_pages=evidence_pages,
            reason=f"Retrieved {len(original_sources)} evidence excerpts.",
        )
    )

    sources = [
        source.model_copy(
            update={
                "excerpt": (
                    f"Document metadata supplied at upload: company="
                    f"{document.company_name or 'unspecified'}; filing="
                    f"{document.filing_type or 'unspecified'}; fiscal-year filing="
                    f"{document.fiscal_year or 'unspecified'}.\n"
                    f"PDF source text: {source.excerpt}"
                )
            }
        )
        for source in original_sources
    ]
    tables = [table for page in document.pages for table in page.year_tables]
    try:
        announce(f"Preparing an answer from {len(original_sources)} excerpts")
        response = answer_question(context.question, sources, tables)
    except Exception as exc:
        trace.append(
            WorkflowTraceEntry(
                stage="answer",
                decision="stop",
                evidence_pages=evidence_pages,
                reason=f"Answer generation failed ({type(exc).__name__}); workflow stopped.",
            )
        )
        log_research_trace(run_id, document.document_id, trace)
        raise

    if "verifier-directed repair attempted" in response.method.casefold():
        trace.append(
            WorkflowTraceEntry(
                stage="answer",
                decision="retry",
                evidence_pages=evidence_pages,
                reason="The verifier rejected the first draft; one repair was attempted.",
            )
        )
    trace.append(
        WorkflowTraceEntry(
            stage="answer",
            decision="continue",
            evidence_pages=list(dict.fromkeys(source.page_number for source in response.sources)),
            reason="An answer result was produced; verification outcome follows.",
        )
    )

    announce("Evaluating evidence and verification status")
    if "conflicting table evidence" in response.method.casefold():
        status: VerificationStatus = "partial"
        issues = [response.answer]
        verification_reason = "Conflicting table values limit the conclusion."
    elif not response.found_evidence:
        status = "rejected"
        issues = [response.method]
        verification_reason = "The answer did not pass evidence verification."
    elif "no model request made" in response.method:
        status = "partial"
        issues = ["Evidence was retrieved but no synthesized, verified answer was produced."]
        verification_reason = "Evidence was found, but no conclusion was synthesized."
    else:
        status = "accepted"
        issues = []
        verification_reason = "The answer passed the configured evidence checks."

    decisions_by_status: dict[VerificationStatus, WorkflowDecision] = {
        "accepted": "accept",
        "partial": "partial",
        "rejected": "reject",
    }
    verification_decision = decisions_by_status[status]
    trace.append(
        WorkflowTraceEntry(
            stage="verification",
            decision=verification_decision,
            evidence_pages=list(dict.fromkeys(source.page_number for source in response.sources)),
            reason=verification_reason,
        )
    )
    log_research_trace(run_id, document.document_id, trace)
    return VerificationResult(
        status=status,
        run_id=run_id,
        response=response,
        issues=issues,
        trace=trace,
    )
