"""Durable, deduplicated reconciliation jobs for the single-user prototype."""

from uuid import uuid4

import psycopg
from psycopg.types.json import Jsonb

from app.services.postgres_document_store import PostgresDocumentStore
from app.services.reconciliation import reconcile

MAX_ATTEMPTS = 3


def enqueue(url: str, document_id: str) -> str:
    """Reuse the job for the same immutable report."""
    with psycopg.connect(url) as connection:
        row = connection.execute(
            """INSERT INTO fie.reconciliation_jobs (id, document_id) VALUES (%s, %s)
               ON CONFLICT (document_id) DO UPDATE SET document_id = EXCLUDED.document_id
               RETURNING id""",
            (uuid4(), document_id),
        ).fetchone()
        assert row
        return str(row[0])


def run_one(url: str) -> bool:
    """Claim one job; an expired lease makes interrupted work eligible for retry."""
    with psycopg.connect(url) as connection:
        connection.execute(
            """UPDATE fie.reconciliation_jobs SET status='failed', lease_until=NULL
               WHERE status='running' AND lease_until < now() AND attempts >= %s""",
            (MAX_ATTEMPTS,),
        )
        row = connection.execute(
            """SELECT id, document_id, attempts FROM fie.reconciliation_jobs
               WHERE attempts < %s AND
                 (status = 'queued' OR (status = 'running' AND lease_until < now()))
               ORDER BY created_at FOR UPDATE SKIP LOCKED LIMIT 1""",
            (MAX_ATTEMPTS,),
        ).fetchone()
        if not row:
            return False
        job, document_id, attempts = row
        connection.execute(
            """UPDATE fie.reconciliation_jobs SET status='running', attempts=attempts+1,
               lease_until=now()+interval '10 minutes' WHERE id=%s""",
            (job,),
        )
    try:
        document = PostgresDocumentStore(url).get(str(document_id))
        if document is None:
            raise ValueError("Report missing")
        result = [item.model_dump(mode="json") for item in reconcile(document)]
    except Exception:
        with psycopg.connect(url) as connection:
            connection.execute(
                """UPDATE fie.reconciliation_jobs SET status=%s, lease_until=NULL
                   WHERE id=%s AND attempts=%s AND status='running' AND lease_until > now()""",
                ("failed" if attempts + 1 >= MAX_ATTEMPTS else "queued", job, attempts + 1),
            )
        raise
    with psycopg.connect(url) as connection:
        updated = connection.execute(
            """UPDATE fie.reconciliation_jobs SET status='completed', result=%s, lease_until=NULL
               WHERE id=%s AND attempts=%s AND status='running' AND lease_until > now()""",
            (Jsonb(result), job, attempts + 1),
        )
    return updated.rowcount == 1


def get_job(url: str, job_id: str) -> dict[str, object] | None:
    with psycopg.connect(url) as connection:
        row = connection.execute(
            "SELECT status, attempts, result FROM fie.reconciliation_jobs WHERE id=%s", (job_id,)
        ).fetchone()
    return {"status": row[0], "attempts": row[1], "result": row[2]} if row else None
