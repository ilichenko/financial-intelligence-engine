"""Select the report backend at the application boundary."""

import os

from app.services.document_store import DocumentStore, InMemoryDocumentStore
from app.services.postgres_document_store import PostgresDocumentStore


def create_document_store() -> DocumentStore:
    """Use persistent storage only when a database has been configured."""
    database_url = os.getenv("DATABASE_URL")
    if database_url:
        return PostgresDocumentStore(database_url)
    return InMemoryDocumentStore()
