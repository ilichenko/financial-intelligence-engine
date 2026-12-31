"""Job recovery checks against a dedicated, migrated PostgreSQL test database."""

import os
from pathlib import Path

import psycopg
import pytest

from app.services import postgres_document_store, reconciliation_jobs
from app.services.pdf_reader import PageText
from app.services.postgres_document_store import PostgresDocumentStore


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Requires a migrated test database")
def test_job_deduplication_and_expired_lease(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(url) as connection:
        pending = connection.execute(
            """SELECT 1 FROM fie.reconciliation_jobs
               WHERE status IN ('queued', 'running') LIMIT 1"""
        ).fetchone()
    if pending:
        pytest.skip("The test database contains other pending jobs.")
    monkeypatch.setattr(postgres_document_store, "UPLOAD_DIR", tmp_path)
    store = PostgresDocumentStore(url)
    report = store.add(
        "job-test.pdf", [PageText(1, "Example report")], pdf_contents=b"%PDF-1.4 test"
    )
    try:
        job = reconciliation_jobs.enqueue(url, report.document_id)
        assert reconciliation_jobs.enqueue(url, report.document_id) == job
        with psycopg.connect(url) as connection:
            connection.execute(
                """UPDATE fie.reconciliation_jobs SET status='running', attempts=3,
                   lease_until=now()-interval '1 minute' WHERE id=%s""",
                (job,),
            )
        assert not reconciliation_jobs.run_one(url)
        assert reconciliation_jobs.get_job(url, job) == {
            "status": "failed",
            "attempts": 3,
            "result": None,
        }
    finally:
        store.delete(report.document_id)


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Requires a migrated test database")
def test_late_worker_cannot_overwrite_failed_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = os.environ["TEST_DATABASE_URL"]
    with psycopg.connect(url) as connection:
        pending = connection.execute(
            "SELECT 1 FROM fie.reconciliation_jobs WHERE status IN ('queued', 'running') LIMIT 1"
        ).fetchone()
    if pending:
        pytest.skip("The test database contains other pending jobs.")
    monkeypatch.setattr(postgres_document_store, "UPLOAD_DIR", tmp_path)
    store = PostgresDocumentStore(url)
    report = store.add("late.pdf", [PageText(1, "Example")], pdf_contents=b"%PDF-1.4 test")
    try:
        job = reconciliation_jobs.enqueue(url, report.document_id)

        def finish_after_expiry(document: object) -> list:
            with psycopg.connect(url) as connection:
                connection.execute(
                    """UPDATE fie.reconciliation_jobs SET status='failed',
                       lease_until=NULL WHERE id=%s""",
                    (job,),
                )
            return []

        monkeypatch.setattr(reconciliation_jobs, "reconcile", finish_after_expiry)
        assert not reconciliation_jobs.run_one(url)
        assert reconciliation_jobs.get_job(url, job)["status"] == "failed"
    finally:
        store.delete(report.document_id)
