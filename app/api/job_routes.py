"""Authenticated reconciliation job endpoints."""

import os
from uuid import UUID

from fastapi import APIRouter, HTTPException

from app.services.postgres_document_store import PostgresDocumentStore
from app.services.reconciliation_jobs import enqueue, get_job

router = APIRouter(prefix="/research/jobs")


def database_url() -> str:
    url = os.getenv("DATABASE_URL")
    if not url:
        raise HTTPException(503, "PostgreSQL is required for background jobs.")
    return url


@router.post("/reconciliation/{document_id}")
def create_job(document_id: UUID) -> dict[str, str]:
    url = database_url()
    if PostgresDocumentStore(url).get(str(document_id)) is None:
        raise HTTPException(404, "Report not found.")
    return {"job_id": enqueue(url, str(document_id))}


@router.get("/{job_id}")
def read_job(job_id: UUID) -> dict[str, object]:
    result = get_job(database_url(), str(job_id))
    if result is None:
        raise HTTPException(404, "Job not found.")
    return result
