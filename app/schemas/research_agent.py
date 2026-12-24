"""Typed contracts for the bounded financial research agent."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.schemas.answers import AnswerResponse, SourceExcerpt
from app.schemas.research_workflow import ResearchAnswerResponse
from app.services.answer_validation import ModelAnswer


class AgentContext(BaseModel):
    """User question and the reports the agent is permitted to inspect."""

    question: str = Field(min_length=3, max_length=1000)
    document_ids: list[str] = Field(min_length=1, max_length=5)

    @model_validator(mode="after")
    def document_ids_must_be_distinct(self) -> "AgentContext":
        """Avoid ambiguous duplicate report scope."""
        if len(set(self.document_ids)) != len(self.document_ids):
            raise ValueError("An agent run must use distinct report IDs.")
        return self


class RetrieveReportEvidenceArguments(BaseModel):
    """Arguments exposed to the model for the evidence-search function."""

    model_config = ConfigDict(extra="forbid")

    document_id: str = Field(min_length=1, max_length=128)
    query: str = Field(min_length=3, max_length=1000)
    limit: int = Field(default=5, ge=1, le=5)


class AgentToolCall(BaseModel):
    """Allowlisted tool call emitted by the model for agent dispatch."""

    call_id: str = Field(min_length=1, max_length=128)
    name: Literal["retrieve_report_evidence", "analyze_profitability", "answer_report_question"]
    arguments: RetrieveReportEvidenceArguments


class AgentModelDecision(BaseModel):
    """One model turn: request a tool or return a final answer."""

    tool_call: AgentToolCall | None = None
    final_answer: str | None = Field(default=None, min_length=1, max_length=12000)
    final_evidence: ModelAnswer | None = None

    @model_validator(mode="after")
    def require_one_decision(self) -> "AgentModelDecision":
        """Reject empty or ambiguous model turns."""
        if self.tool_call is not None and (self.final_answer is not None or self.final_evidence):
            raise ValueError("A model turn cannot request a tool and answer at once.")
        if self.tool_call is None and (self.final_answer is None or self.final_evidence is None):
            raise ValueError("A model turn must contain exactly one tool call or final answer.")
        if (
            self.final_answer is not None
            and self.final_evidence is not None
            and self.final_answer != self.final_evidence.answer
        ):
            raise ValueError("The answer text must match its evidence-bearing draft exactly.")
        return self


class ReportEvidenceResult(BaseModel):
    """Page-linked evidence returned by the report retrieval tool."""

    document_id: str
    filename: str
    sources: list[SourceExcerpt] = Field(max_length=5)
    analysis: str | None = None
    verified_answer: AnswerResponse | None = None
    workflow_result: ResearchAnswerResponse | None = None


class AgentToolObservation(BaseModel):
    """One executed tool request and its page-linked result."""

    call: AgentToolCall
    result: ReportEvidenceResult


class AgentToolFailure(BaseModel):
    """Safe summary of a rejected or unavailable tool call."""

    call_id: str
    reason: Literal["authorization", "report_missing", "tool_error"]


class AgentLoopResult(BaseModel):
    """Bounded agent outcome before independent answer verification."""

    status: Literal["completed", "turn_limit", "time_limit", "tool_error"]
    final_answer: str | None = None
    verified_answer: AnswerResponse | None = None
    workflow_result: ResearchAnswerResponse | None = None
    observations: list[AgentToolObservation] = Field(default_factory=list)
    failures: list[AgentToolFailure] = Field(default_factory=list)
    turns: int = Field(ge=0)
