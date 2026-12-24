"""Read-only tools available to the bounded financial research agent."""

from collections.abc import Callable

from app.schemas.answers import SourceExcerpt
from app.schemas.research_agent import (
    AgentContext,
    AgentToolCall,
    ReportEvidenceResult,
    RetrieveReportEvidenceArguments,
)
from app.services.document_store import Document, DocumentStore
from app.services.profitability_research import is_cost_increase_question, is_profitability_question
from app.services.question_answering import retrieve_sources
from app.services.research import research_document

EvidenceRetriever = Callable[[Document, str, int], list[SourceExcerpt]]
EvidenceTool = Callable[[AgentContext, RetrieveReportEvidenceArguments], ReportEvidenceResult]


class AgentToolError(RuntimeError):
    """Base error for a denied or unavailable agent tool operation."""


class AgentToolAuthorizationError(AgentToolError):
    """The tool attempted to access a report outside the user's selected scope."""


class AgentToolNotFoundError(AgentToolError):
    """The selected report is not available in the configured document store."""


class ResearchAgentToolRegistry:
    """Dispatch validated agent calls to the permitted read-only functions."""

    def __init__(
        self,
        document_store: DocumentStore,
        evidence_retriever: EvidenceRetriever = retrieve_sources,
    ) -> None:
        self._document_store = document_store
        self._tools: dict[str, EvidenceTool] = {
            "retrieve_report_evidence": self._retrieve_report_evidence,
            "analyze_profitability": self._analyze_profitability,
            "answer_report_question": self._answer_report_question,
        }
        self._evidence_retriever = evidence_retriever

    def execute(self, context: AgentContext, tool_call: AgentToolCall) -> ReportEvidenceResult:
        """Run one allowlisted tool after enforcing request-scoped report access."""
        handler = self._tools.get(tool_call.name)
        if handler is None:
            raise AgentToolError(f"Tool '{tool_call.name}' is not available.")
        return handler(context, tool_call.arguments)

    def _retrieve_report_evidence(
        self,
        context: AgentContext,
        arguments: RetrieveReportEvidenceArguments,
    ) -> ReportEvidenceResult:
        if arguments.document_id not in context.document_ids:
            raise AgentToolAuthorizationError("The report was not selected for this research run.")

        document = self._document_store.get(arguments.document_id)
        if document is None:
            raise AgentToolNotFoundError("The selected report is no longer available.")

        retrieved = self._evidence_retriever(document, arguments.query, arguments.limit)
        sources = [
            source.model_copy(
                update={"document_id": document.document_id, "filename": document.filename}
            )
            for source in retrieved[: arguments.limit]
        ]
        return ReportEvidenceResult(
            document_id=document.document_id,
            filename=document.filename,
            sources=sources,
        )

    def _analyze_profitability(
        self,
        context: AgentContext,
        arguments: RetrieveReportEvidenceArguments,
    ) -> ReportEvidenceResult:
        if arguments.document_id not in context.document_ids:
            raise AgentToolAuthorizationError("The report was not selected for this research run.")
        if not (
            is_profitability_question(context.question)
            or is_cost_increase_question(context.question)
        ):
            raise AgentToolError("The profitability tool only handles profitability questions.")
        document = self._document_store.get(arguments.document_id)
        if document is None:
            raise AgentToolNotFoundError("The selected report is no longer available.")
        answer = research_document(document, context.question)
        return ReportEvidenceResult(
            document_id=document.document_id,
            filename=document.filename,
            sources=answer.sources[:5],
            analysis=answer.answer,
            verified_answer=answer,
            workflow_result=answer,
        )

    def _answer_report_question(
        self,
        context: AgentContext,
        arguments: RetrieveReportEvidenceArguments,
    ) -> ReportEvidenceResult:
        if arguments.document_id not in context.document_ids:
            raise AgentToolAuthorizationError("The report was not selected for this research run.")
        document = self._document_store.get(arguments.document_id)
        if document is None:
            raise AgentToolNotFoundError("The selected report is no longer available.")
        answer = research_document(document, context.question)
        return ReportEvidenceResult(
            document_id=document.document_id,
            filename=document.filename,
            sources=answer.sources[:5],
            analysis=answer.answer,
            verified_answer=answer,
            workflow_result=answer,
        )
