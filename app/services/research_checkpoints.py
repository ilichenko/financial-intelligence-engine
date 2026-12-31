"""Durable, page-based research exercise using LangGraph checkpoints."""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Annotated, Literal, TypedDict
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from pydantic import BaseModel, ConfigDict, Field
from typing_extensions import NotRequired, Required

from app.schemas.answers import SourceExcerpt
from app.services.answer_generator import (
    AnswerGenerationError,
    MissingApiKeyError,
    UnsupportedProviderError,
)
from app.services.document_store import DocumentStore
from app.services.profitability_research import is_cost_increase_question, is_profitability_question
from app.services.progress import announce
from app.services.question_answering import retrieve_sources
from app.services.research import DriverEvidence, profitability_answer, research_document
from app.services.research_specialists import (
    FinancialFindings,
    NarrativeFindings,
    financial_analyst,
    narrative_analyst,
    prepare_narrative,
)
from app.services.research_supervisor import (
    MAX_SUPERVISOR_DECISIONS,
    ModelSupervisor,
    Supervisor,
    SupervisorRoute,
    fallback_decision,
)


def merge_specialist_steps(left: list[str], right: list[str]) -> list[str]:
    """Combine parallel completion records in a stable, duplicate-free order."""
    return sorted(set(left) | set(right))


class CheckpointState(TypedDict, total=False):
    """Store only JSON-compatible data across process restarts."""

    document_id: Required[str]
    question: Required[str]
    sources: NotRequired[list[dict[str, object]]]
    verified_sources: NotRequired[list[dict[str, object]]]
    requires_review: NotRequired[bool]
    request_review: NotRequired[bool]
    review_reason: NotRequired[str]
    review_decision: NotRequired[dict[str, object]]
    outcome: NotRequired[Literal["completed", "approved", "rejected", "unresolved"]]
    generate_answer: NotRequired[bool]
    answer_result: NotRequired[dict[str, object]]
    answer_error: NotRequired[str]
    financial_findings: NotRequired[dict[str, object]]
    narrative_findings: NotRequired[dict[str, object]]
    narrative_error: NotRequired[str]
    narrative_evidence: NotRequired[dict[str, object]]
    specialist_steps: Annotated[list[str], merge_specialist_steps]
    supervisor_route: SupervisorRoute
    supervisor_history: list[dict[str, object]]


class FinancialUpdate(TypedDict, total=False):
    financial_findings: dict[str, object]
    answer_error: str
    specialist_steps: list[str]


class NarrativeEvidenceUpdate(TypedDict, total=False):
    narrative_evidence: dict[str, object]
    specialist_steps: list[str]


class ReviewDecision(BaseModel):
    """A human decision recorded with the investigation."""

    model_config = ConfigDict(extra="forbid")
    approved: bool
    reason: str = Field(min_length=1, max_length=1000)


def excerpt_on_page(excerpt: str, page_text: str) -> bool:
    """Check text after removing retrieval's boundary truncation markers."""
    remaining = " ".join(page_text.split())
    for passage in excerpt.split("[… separate passage …]"):
        normalized = " ".join(passage.split()).strip("…").strip()
        position = remaining.find(normalized)
        if not normalized or position < 0:
            return False
        remaining = remaining[position + len(normalized) :]
    return True


@contextmanager
def postgres_checkpointer(database_url: str) -> Iterator[PostgresSaver]:
    """Open a checkpoint connection and initialize LangGraph's tables."""
    with PostgresSaver.from_conn_string(database_url) as saver:
        saver.setup()
        yield saver


def build_checkpoint_graph(
    store: DocumentStore, saver: BaseCheckpointSaver[str], supervisor: Supervisor | None = None
) -> CompiledStateGraph[CheckpointState, None, CheckpointState, CheckpointState]:
    """Compile a checkpointed workflow with an optional human review."""

    def retrieve(state: CheckpointState) -> CheckpointState:
        announce("Retrieving report passages")
        document = store.get(state["document_id"])
        if document is None:
            raise ValueError("The selected report is unavailable.")
        sources = retrieve_sources(document, state["question"])
        return {
            **state,
            "document_id": state["document_id"],
            "question": state["question"],
            "sources": [source.model_dump(mode="json") for source in sources],
        }

    def verify(state: CheckpointState) -> CheckpointState:
        announce("Checking passages against original pages")
        document = store.get(state["document_id"])
        if document is None:
            raise ValueError("The selected report is unavailable.")
        pages = {page.page_number: " ".join(page.text.split()) for page in document.pages}
        sources = [SourceExcerpt.model_validate(item) for item in state.get("sources", [])]
        verified = [
            source
            for source in sources
            if excerpt_on_page(source.excerpt, pages.get(source.page_number, ""))
        ]
        return {
            **state,
            "document_id": state["document_id"],
            "question": state["question"],
            "verified_sources": [source.model_dump(mode="json") for source in verified],
            "requires_review": not sources or len(verified) != len(sources),
        }

    def route_review(state: CheckpointState) -> Literal["review", "finish"]:
        return "review" if state.get("requires_review") or state.get("request_review") else "finish"

    def review(state: CheckpointState) -> CheckpointState:
        response = interrupt(
            {
                "reason": state.get("review_reason", "Evidence is incomplete or needs review."),
                "verified_count": len(state.get("verified_sources", [])),
                "requires_review": state.get("requires_review", False),
            }
        )
        decision = ReviewDecision.model_validate(response)
        outcome: Literal["approved", "rejected", "unresolved"] = "rejected"
        if decision.approved:
            outcome = "unresolved" if state.get("requires_review") else "approved"
        return {**state, "review_decision": decision.model_dump(), "outcome": outcome}

    def finish(state: CheckpointState) -> CheckpointState:
        return {**state, "outcome": "completed"}

    def after_review(state: CheckpointState) -> Literal["supervisor", "answer", "end"]:
        if state.get("outcome") != "approved" or not state.get("generate_answer"):
            return "end"
        question = state["question"]
        if is_profitability_question(question) or is_cost_increase_question(question):
            return "supervisor"
        return "answer"

    def supervise(state: CheckpointState) -> dict[str, object]:
        announce("Supervisor is selecting the next research action")
        history = list(state.get("supervisor_history", []))
        if "answer_result" in state or state.get("answer_error"):
            history.append(
                {
                    "next_agent": "finish",
                    "objective": "Return the completed result.",
                    "fallback": False,
                }
            )
            announce("Supervisor finished the research workflow")
            return {"supervisor_route": "finish", "supervisor_history": history}
        available: list[SupervisorRoute] = []
        if "financial_findings" not in state:
            available.append("financial")
        if "narrative_evidence" not in state:
            available.append("narrative")
        if len(available) == 2:
            available.insert(0, "parallel")
        if not available:
            available.append("verify")
        if len(history) >= MAX_SUPERVISOR_DECISIONS:
            return {
                "supervisor_route": "finish",
                "answer_error": "Supervisor decision limit reached.",
            }
        fallback = False
        try:
            decision = (supervisor or ModelSupervisor()).decide(state["question"], available)
            if decision.next_agent not in available:
                raise ValueError("Route is unavailable.")
        except (RuntimeError, ValueError):
            decision = fallback_decision(available)
            fallback = True
        announce(f"Supervisor selected {decision.next_agent}" + (" · fallback" if fallback else ""))
        history.append({**decision.model_dump(), "fallback": fallback})
        return {"supervisor_route": decision.next_agent, "supervisor_history": history}

    def supervisor_route(state: CheckpointState) -> SupervisorRoute:
        return state["supervisor_route"]

    def start_specialists(state: CheckpointState) -> dict[str, object]:
        return {}

    def financial(state: CheckpointState) -> FinancialUpdate:
        announce("Financial specialist is analyzing reported figures")
        document = store.get(state["document_id"])
        if document is None:
            return {"answer_error": "The selected report is unavailable."}
        findings = financial_analyst(document, state["question"])
        return {
            "financial_findings": findings.model_dump(mode="json"),
            "specialist_steps": ["financial"],
        }

    def prepare(state: CheckpointState) -> NarrativeEvidenceUpdate:
        announce("Narrative specialist is retrieving explanations")
        document = store.get(state["document_id"])
        if document is None:
            return {}
        evidence = prepare_narrative(document, state["question"])
        return {
            "narrative_evidence": evidence.model_dump(mode="json"),
            "specialist_steps": ["narrative_evidence"],
        }

    def narrative(state: CheckpointState) -> CheckpointState:
        announce("Checking narrative claims against evidence")
        document = store.get(state["document_id"])
        if document is None or "financial_findings" not in state:
            return {**state, "answer_error": "Financial findings are unavailable."}
        findings = FinancialFindings.model_validate(state["financial_findings"])
        try:
            evidence = (
                DriverEvidence.model_validate(state["narrative_evidence"])
                if "narrative_evidence" in state
                else None
            )
            result = narrative_analyst(document, state["question"], findings, evidence)
        except (AnswerGenerationError, MissingApiKeyError, UnsupportedProviderError):
            return {**state, "narrative_error": "Narrative analysis was unavailable."}
        return {**state, "narrative_findings": result.model_dump(mode="json")}

    def combine(state: CheckpointState) -> CheckpointState:
        announce("Combining verified findings")
        document = store.get(state["document_id"])
        if document is None or "financial_findings" not in state:
            return {**state, "answer_error": "Financial findings are unavailable."}
        financial = FinancialFindings.model_validate(state["financial_findings"])
        workflow = (
            NarrativeFindings.model_validate(state["narrative_findings"]).response
            if "narrative_findings" in state
            else financial.response.model_copy(deep=True)
        )
        result = profitability_answer(
            document,
            financial.response,
            workflow,
            financial.response.reports[0].model_copy(deep=True),
            uuid4().hex[:12],
        )
        if result.statement is not None:
            result.statement.notes.extend(
                f"{check.formula} · {check.period}: {check.outcome}"
                for check in financial.reconciliations
            )
        if state.get("narrative_error"):
            result.status = "partial" if result.found_evidence else "rejected"
            result.method += "; narrative analysis unavailable"
        return {**state, "answer_result": result.model_dump(mode="json")}

    def answer(state: CheckpointState) -> CheckpointState:
        document = store.get(state["document_id"])
        if document is None:
            return {**state, "answer_error": "The selected report is unavailable."}
        try:
            result = research_document(document, state["question"])
        except (AnswerGenerationError, MissingApiKeyError, UnsupportedProviderError):
            return {
                **state,
                "answer_error": "The answer service could not complete the research. Start a new review to retry.",
            }
        return {**state, "answer_result": result.model_dump(mode="json")}

    graph = StateGraph(CheckpointState)
    graph.add_node("retrieve", retrieve)
    graph.add_node("verify", verify)
    graph.add_node("review", review)
    graph.add_node("finish", finish)
    graph.add_node("answer", answer)
    graph.add_node("supervisor", supervise)
    graph.add_node("financial", financial)
    graph.add_node("specialists", start_specialists)
    graph.add_node("prepare_narrative", prepare)
    graph.add_node("parallel_financial", financial)
    graph.add_node("parallel_narrative", prepare)
    graph.add_node("join_specialists", start_specialists)
    graph.add_node("narrative", narrative)
    graph.add_node("combine", combine)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "verify")
    graph.add_conditional_edges("verify", route_review, {"review": "review", "finish": "finish"})
    graph.add_conditional_edges(
        "review", after_review, {"supervisor": "supervisor", "answer": "answer", "end": END}
    )
    graph.add_conditional_edges(
        "supervisor",
        supervisor_route,
        {
            "financial": "financial",
            "narrative": "prepare_narrative",
            "parallel": "specialists",
            "verify": "narrative",
            "finish": END,
        },
    )
    graph.add_edge("specialists", "parallel_financial")
    graph.add_edge("specialists", "parallel_narrative")
    graph.add_edge(["parallel_financial", "parallel_narrative"], "join_specialists")
    graph.add_edge("join_specialists", "supervisor")
    graph.add_edge("financial", "supervisor")
    graph.add_edge("prepare_narrative", "supervisor")
    graph.add_edge("narrative", "combine")
    graph.add_edge("combine", "supervisor")
    graph.add_edge("answer", END)
    graph.add_edge("finish", END)
    return graph.compile(checkpointer=saver)
