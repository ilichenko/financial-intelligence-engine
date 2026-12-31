"""Start, inspect or resume a PostgreSQL-backed research exercise."""

import argparse
import os

from dotenv import load_dotenv
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command

from app.services.postgres_document_store import PostgresDocumentStore
from app.services.research_checkpoints import build_checkpoint_graph, postgres_checkpointer


def main() -> None:
    """Use a stable thread ID across separate invocations."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["start", "status", "resume"])
    parser.add_argument("--thread", required=True)
    parser.add_argument("--document")
    parser.add_argument("--question")
    parser.add_argument(
        "--review", action="store_true", help="Request human review after verification"
    )
    parser.add_argument("--decision", choices=["approve", "reject"])
    parser.add_argument("--reason")
    args = parser.parse_args()
    if args.action == "start" and not (args.document and args.question):
        parser.error("start requires --document and --question")
    if args.action == "resume" and not (args.decision and args.reason):
        parser.error("resume requires --decision and --reason")
    load_dotenv()
    url = os.getenv("DATABASE_URL")
    if not url:
        parser.error("Set DATABASE_URL before running this exercise.")
    config: RunnableConfig = {"configurable": {"thread_id": args.thread}}
    with postgres_checkpointer(url) as saver:
        graph = build_checkpoint_graph(PostgresDocumentStore(url), saver)
        snapshot = graph.get_state(config)
        if args.action == "start":
            if snapshot.values:
                parser.error("Thread already exists. Choose a new thread ID.")
            graph.invoke(
                {
                    "document_id": args.document,
                    "question": args.question,
                    "request_review": args.review,
                    "review_reason": "Requested review of retrieved evidence.",
                },
                config,
            )
        elif args.action == "resume":
            if not snapshot.next:
                parser.error("No paused workflow found for this thread.")
            graph.invoke(
                Command(resume={"approved": args.decision == "approve", "reason": args.reason}),
                config,
            )
        snapshot = graph.get_state(config)
        print(f"Thread: {args.thread}")
        print(f"Next nodes: {', '.join(snapshot.next) or 'finished'}")
        print(f"Retrieved excerpts: {len(snapshot.values.get('sources', []))}")
        print(f"Verified excerpts: {len(snapshot.values.get('verified_sources', []))}")
        print(
            f"Outcome: {snapshot.values.get('outcome', 'awaiting review' if snapshot.next else 'unknown')}"
        )
        if snapshot.values.get("review_decision"):
            print(f"Review decision: {snapshot.values['review_decision']}")


if __name__ == "__main__":
    main()
