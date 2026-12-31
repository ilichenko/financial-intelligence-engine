"""Review streaming preserves activity, final state and safe failures."""

import json
from contextlib import nullcontext
from uuid import uuid4

import pytest
from fastapi import HTTPException
from langgraph.checkpoint.memory import InMemorySaver

from app.api import review_routes
from app.services.document_store import InMemoryDocumentStore
from app.services.pdf_reader import PageText
from app.services.progress import announce
from tests.test_api import client


@pytest.fixture(autouse=True)
def auth(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APP_USERNAME", "test-user")
    monkeypatch.setenv("APP_PASSWORD", "test-password")


def test_review_stream_forwards_activity_and_saved_view(monkeypatch: pytest.MonkeyPatch) -> None:
    def start(body: review_routes.StartReview) -> dict[str, object]:
        announce("Retrieving report passages")
        return {"thread_id": "saved-review", "pending": True, "question": body.question}

    monkeypatch.setattr(review_routes, "start_review", start)
    response = client.post(
        "/research/reviews/stream", json={"document_id": "report", "question": "Revenue?"}
    )
    events = [json.loads(line) for line in response.text.splitlines()]
    assert events[0] == {"stage": "Retrieving report passages"}
    assert events[-1]["record"]["thread_id"] == "saved-review"


def test_review_api_recovers_and_finishes_a_review(monkeypatch: pytest.MonkeyPatch) -> None:
    store = InMemoryDocumentStore()
    report = store.add("sample.pdf", [PageText(1, "Revenue was 100 million.")])
    saver = InMemorySaver()
    monkeypatch.setenv("DATABASE_URL", "fixture")
    monkeypatch.setenv("AI_PROVIDER", "extractive")
    monkeypatch.setattr(review_routes, "PostgresDocumentStore", lambda _: store)
    monkeypatch.setattr(review_routes, "postgres_checkpointer", lambda _: nullcontext(saver))
    path = "/research/reviews"
    response = client.post(
        path, json={"document_id": report.document_id, "question": "What was revenue?"}
    )
    assert response.status_code == 200 and response.json()["pending"]
    record_path = f"{path}/{response.json()['thread_id']}"
    assert client.get(record_path).json()["pending"]
    decision = {"approved": False, "reason": "Insufficient evidence"}
    result = client.post(f"{record_path}/decision", json=decision)
    assert result.status_code == 200
    assert result.json()["outcome"] == "rejected"
    assert not result.json()["pending"]
    assert client.get(record_path).json() == result.json()
    assert client.post(f"{record_path}/decision", json=decision).status_code == 409
    assert client.get(f"{path}/{uuid4()}").status_code == 404
    assert (
        client.post(path, json={"document_id": str(uuid4()), "question": "Revenue?"}).status_code
        == 404
    )


@pytest.mark.parametrize("http_error", [True, False])
def test_review_decision_stream_returns_safe_error(
    monkeypatch: pytest.MonkeyPatch, http_error: bool
) -> None:
    def decide(thread: str, decision: review_routes.ReviewDecision) -> dict[str, object]:
        if http_error:
            raise HTTPException(409, "This review is unavailable or already finished.")
        raise RuntimeError("private connection details")

    monkeypatch.setattr(review_routes, "decide_review", decide)
    response = client.post(
        "/research/reviews/thread/decision/stream",
        json={"approved": True, "reason": "Checked pages"},
    )
    events = [json.loads(line) for line in response.text.splitlines()]
    assert len(events) == 1
    assert "error" in events[0]
    assert "private connection details" not in response.text


def test_review_decision_stream_delivers_supervisor_activity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def decide(thread: str, decision: review_routes.ReviewDecision) -> dict[str, object]:
        announce("Supervisor selected parallel")
        announce("Combining verified findings")
        return {"thread_id": thread, "pending": False, "outcome": "approved"}

    monkeypatch.setattr(review_routes, "decide_review", decide)
    response = client.post(
        "/research/reviews/thread/decision/stream",
        json={"approved": True, "reason": "Checked pages"},
    )
    events = [json.loads(line) for line in response.text.splitlines()]
    assert [event["stage"] for event in events[:-1]] == [
        "Supervisor selected parallel",
        "Combining verified findings",
    ]
    assert events[-1]["record"]["outcome"] == "approved"
