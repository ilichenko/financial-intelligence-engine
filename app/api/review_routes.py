"""Browser endpoints for the checkpointed evidence review exercise."""

import os
from uuid import uuid4

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.api.review_stream import stream_review
from app.services.postgres_document_store import PostgresDocumentStore
from app.services.research_checkpoints import (
    ReviewDecision,
    build_checkpoint_graph,
    postgres_checkpointer,
)

router = APIRouter(prefix="/research/reviews")


class StartReview(BaseModel):
    document_id: str
    question: str = Field(min_length=3, max_length=1000)


def database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise HTTPException(503, "PostgreSQL is required for evidence reviews.")
    return url


def review_view(thread: str, values: dict[str, object], pending: bool) -> dict[str, object]:
    return {
        "thread_id": thread,
        "pending": pending,
        "question": values.get("question"),
        "sources": values.get("verified_sources", []),
        "outcome": values.get("outcome"),
        "review_decision": values.get("review_decision"),
        "answer_result": values.get("answer_result"),
        "answer_error": values.get("answer_error"),
        "supervisor_history": values.get("supervisor_history", []),
        "requires_review": values.get("requires_review", False),
    }


@router.post("")
def start_review(body: StartReview) -> dict[str, object]:
    url = database_url()
    store = PostgresDocumentStore(url)
    if store.get(body.document_id) is None:
        raise HTTPException(404, "Report not found.")
    thread = str(uuid4())
    config: RunnableConfig = {"configurable": {"thread_id": thread}}
    with postgres_checkpointer(url) as saver:
        graph = build_checkpoint_graph(store, saver)
        graph.invoke(
            {
                "document_id": body.document_id,
                "question": body.question,
                "request_review": True,
                "generate_answer": True,
                "review_reason": "User requested evidence review.",
            },
            config,
        )
        snapshot = graph.get_state(config)
        return review_view(thread, snapshot.values, bool(snapshot.next))


@router.post("/{thread}/decision")
def decide_review(thread: str, decision: ReviewDecision) -> dict[str, object]:
    url = database_url()
    config: RunnableConfig = {"configurable": {"thread_id": thread}}
    with postgres_checkpointer(url) as saver:
        graph = build_checkpoint_graph(PostgresDocumentStore(url), saver)
        snapshot = graph.get_state(config)
        if snapshot.next != ("review",):
            raise HTTPException(409, "This review is unavailable or already finished.")
        graph.invoke(Command(resume=decision.model_dump()), config)
        snapshot = graph.get_state(config)
        return review_view(thread, snapshot.values, bool(snapshot.next))


@router.post("/stream")
def start_review_stream(body: StartReview) -> StreamingResponse:
    """Stream evidence preparation until the persisted review is ready."""
    return stream_review(lambda: start_review(body))


@router.post("/{thread}/decision/stream")
def decide_review_stream(thread: str, decision: ReviewDecision) -> StreamingResponse:
    """Stream specialist and supervisor activity after a review decision."""
    return stream_review(lambda: decide_review(thread, decision))


@router.get("/{thread}")
def get_review(thread: str) -> dict[str, object]:
    """Recover a saved review after a disconnected browser request."""
    url = database_url()
    config: RunnableConfig = {"configurable": {"thread_id": thread}}
    with postgres_checkpointer(url) as saver:
        graph = build_checkpoint_graph(PostgresDocumentStore(url), saver)
        snapshot = graph.get_state(config)
        if not snapshot.values:
            raise HTTPException(404, "Review not found.")
        return review_view(thread, snapshot.values, bool(snapshot.next))
