"""Typed handoff models for the staged research workflow."""

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from app.schemas.answers import AnswerResponse, EvidenceConflict, StatementReview

VerificationStatus = Literal["accepted", "partial", "rejected"]
WorkflowDecision = Literal["continue", "retry", "accept", "partial", "reject", "skip", "stop"]


class ResearchContext(BaseModel):
    """Question and reports shared by the steps in one research run."""

    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def document_ids_must_be_distinct(self) -> "ResearchContext":
        """Reject duplicate IDs before comparing reports."""
        if len(set(self.document_ids)) != len(self.document_ids):
            raise ValueError("A research run must use distinct report IDs.")
        return self


class WorkflowTraceEntry(BaseModel):
    """One stage outcome without copying report text into the trace."""

    stage: Literal[
        "retrieval",
        "answer",
        "financial_analysis",
        "driver_research",
        "verification",
    ]
    decision: WorkflowDecision
    evidence_pages: list[int] = Field(default_factory=list)
    reason: str = Field(max_length=240)


class VerificationResult(BaseModel):
    """Machine-readable verification outcome wrapping the existing answer."""

    status: VerificationStatus = Field(
        description=(
            "accepted: answer passed checks; partial: evidence exists but a conflict "
            "or evidence-only mode limits the conclusion; rejected: evidence is missing "
            "or the draft failed verification"
        )
    )
    run_id: str
    response: AnswerResponse
    issues: list[str] = Field(default_factory=list)
    trace: list[WorkflowTraceEntry] = Field(default_factory=list)


class ResearchAnswerResponse(AnswerResponse):
    """Single-report answer with its workflow trace for inspection."""

    status: VerificationStatus
    statement: StatementReview | None = None
    conflicts: list[EvidenceConflict] = Field(default_factory=list)
    run_id: str | None = None
    trace: list[WorkflowTraceEntry] = Field(default_factory=list)
