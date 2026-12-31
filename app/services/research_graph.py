"""Minimal LangGraph exercise for retrieving and checking report excerpts."""

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from typing_extensions import NotRequired

from app.schemas.answers import SourceExcerpt
from app.services.document_store import Document
from app.services.observability import timed
from app.services.question_answering import retrieve_sources


class ExcerptDecision(TypedDict):
    """Record whether an excerpt occurs on its stated report page."""

    source: SourceExcerpt
    found_on_page: bool


class ResearchGraphState(TypedDict):
    """Required inputs and optional updates shared by the graph nodes."""

    document: Document
    question: str
    sources: NotRequired[list[SourceExcerpt]]
    verified_sources: NotRequired[list[SourceExcerpt]]
    findings: NotRequired[list[ExcerptDecision]]
    requires_review: NotRequired[bool]
    remaining_steps: NotRequired[int]


class RetrievalUpdate(TypedDict):
    """Fields produced by the retrieval node."""

    sources: list[SourceExcerpt]
    remaining_steps: int


class VerificationUpdate(TypedDict):
    """Fields produced by the verification node."""

    verified_sources: list[SourceExcerpt]
    findings: list[ExcerptDecision]
    requires_review: bool
    remaining_steps: int


def retrieve_node(state: ResearchGraphState) -> RetrievalUpdate:
    """Find relevant excerpts in the selected report."""
    with timed("retrieval"):
        sources = retrieve_sources(state["document"], state["question"])
    return {"sources": sources, "remaining_steps": 1}


def verify_node(state: ResearchGraphState) -> VerificationUpdate:
    """Keep excerpts whose page and text occur in the extracted report."""
    pages = {page.page_number: " ".join(page.text.split()) for page in state["document"].pages}
    findings: list[ExcerptDecision] = []
    for source in state["sources"]:
        excerpt = " ".join(source.excerpt.split())
        found = bool(excerpt and excerpt in pages.get(source.page_number, ""))
        findings.append({"source": source, "found_on_page": found})
    verified = [finding["source"] for finding in findings if finding["found_on_page"]]
    return {
        "verified_sources": verified,
        "findings": findings,
        "requires_review": not findings or len(verified) != len(findings),
        "remaining_steps": 0,
    }


def build_research_graph() -> CompiledStateGraph[
    ResearchGraphState, None, ResearchGraphState, ResearchGraphState
]:
    """Compile the deterministic retrieval and excerpt-checking workflow."""
    graph = StateGraph(ResearchGraphState)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("verify", verify_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "verify")
    graph.add_edge("verify", END)
    return graph.compile()
