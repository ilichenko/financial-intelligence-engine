"""Focused financial and narrative specialists for profitability research."""

from pydantic import BaseModel

from app.schemas.answers import ResearchResponse
from app.services.document_store import Document
from app.services.profitability_research import research_profitability
from app.services.reconciliation import Reconciliation, reconcile
from app.services.research import (
    DriverEvidence,
    add_profitability_driver_analysis,
    collect_driver_evidence,
)


class FinancialFindings(BaseModel):
    """Reported figures, calculated changes and accounting checks."""

    response: ResearchResponse
    reconciliations: list[Reconciliation]


class NarrativeFindings(BaseModel):
    """Report explanations and their cited evidence."""

    response: ResearchResponse


def financial_analyst(document: Document, question: str) -> FinancialFindings:
    """Extract comparable figures and run available statement reconciliations."""
    return FinancialFindings(
        response=research_profitability([document], question),
        reconciliations=reconcile(document),
    )


def narrative_analyst(
    document: Document,
    question: str,
    financial: FinancialFindings,
    evidence: DriverEvidence | None = None,
) -> NarrativeFindings:
    """Find supported explanations for the financial changes."""
    response = add_profitability_driver_analysis(
        financial.response.model_copy(deep=True),
        [document],
        question,
        prepared_evidence={document.document_id: evidence} if evidence is not None else None,
    )
    return NarrativeFindings(response=response)


def prepare_narrative(document: Document, question: str) -> DriverEvidence:
    """Retrieve narrative evidence without waiting for financial calculations."""
    return collect_driver_evidence(document, question)
