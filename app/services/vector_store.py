"""Persist report text chunks and their model embeddings in PostgreSQL."""

from __future__ import annotations

import json
import math
import os
from uuid import UUID

import psycopg

Chunk = tuple[int, int, str]
EmbeddedChunk = tuple[int, int, str, list[float]]


class VectorStoreUnavailableError(RuntimeError):
    """The configured persistent embedding store could not be read or written."""


def _database_url() -> str | None:
    url = os.getenv("DATABASE_URL")
    return url if url else None


def _vector_text(values: list[float]) -> str:
    if not values or any(not math.isfinite(value) for value in values):
        raise ValueError("Embeddings must contain finite numeric values.")
    return "[" + ",".join(repr(float(value)) for value in values) + "]"


def load_report_chunks(
    document_id: str,
    model: str,
    chunks: list[Chunk],
) -> dict[int, list[list[float]]] | None:
    """Load vectors only when stored chunk text still matches the report pages."""
    url = _database_url()
    try:
        report_id = UUID(document_id)
    except ValueError:
        return None
    if not url:
        return None

    try:
        with psycopg.connect(url) as connection:
            rows = connection.execute(
                """SELECT page_number, chunk_index, chunk_text, embedding::text
                   FROM fie.report_chunks
                   WHERE document_id = %s AND embedding_model = %s
                   ORDER BY page_number, chunk_index""",
                (report_id, model),
            ).fetchall()
    except psycopg.Error as exc:
        raise VectorStoreUnavailableError(
            "Persistent embeddings are unavailable; check the PostgreSQL vector store."
        ) from exc

    if len(rows) != len(chunks) or any(
        (page_number, chunk_index, chunk_text) != expected
        for (page_number, chunk_index, chunk_text, _), expected in zip(rows, chunks)
    ):
        return None

    page_vectors: dict[int, list[list[float]]] = {}
    try:
        for page_number, _chunk_index, _chunk_text, embedding in rows:
            vector = json.loads(embedding)
            if not vector or any(not math.isfinite(value) for value in vector):
                return None
            page_vectors.setdefault(page_number, []).append(vector)
    except (TypeError, ValueError, json.JSONDecodeError):
        return None
    return page_vectors


def report_chunks_match(
    document_id: str,
    model: str,
    chunks: list[Chunk],
) -> bool | None:
    """Check saved chunk text without transferring embedding vectors."""
    url = _database_url()
    try:
        report_id = UUID(document_id)
    except ValueError:
        return None
    if not url:
        return None

    try:
        with psycopg.connect(url) as connection:
            rows = connection.execute(
                """SELECT page_number, chunk_index, chunk_text
                   FROM fie.report_chunks
                   WHERE document_id = %s AND embedding_model = %s
                   ORDER BY page_number, chunk_index""",
                (report_id, model),
            ).fetchall()
    except psycopg.Error as exc:
        raise VectorStoreUnavailableError(
            "Persistent embeddings are unavailable; check the PostgreSQL vector store."
        ) from exc
    return len(rows) == len(chunks) and all(row == chunk for row, chunk in zip(rows, chunks))


def save_report_chunks(
    document_id: str,
    model: str,
    chunks: list[EmbeddedChunk],
) -> bool:
    """Replace one report/model embedding set; return False without PostgreSQL."""
    url = _database_url()
    try:
        report_id = UUID(document_id)
    except ValueError:
        return False
    if not url:
        return False

    rows = [
        (report_id, page_number, chunk_index, text, model, _vector_text(vector))
        for page_number, chunk_index, text, vector in chunks
    ]
    try:
        with psycopg.connect(url) as connection:
            with connection.transaction():
                connection.execute(
                    """DELETE FROM fie.report_chunks
                       WHERE document_id = %s AND embedding_model = %s""",
                    (report_id, model),
                )
                connection.cursor().executemany(
                    """INSERT INTO fie.report_chunks (
                           document_id, page_number, chunk_index, chunk_text,
                           embedding_model, embedding
                       ) VALUES (%s, %s, %s, %s, %s, %s::vector)""",
                    rows,
                )
    except psycopg.Error as exc:
        raise VectorStoreUnavailableError(
            "Could not save report embeddings; check the PostgreSQL vector store."
        ) from exc
    return True


def search_report_pages(
    document_id: str,
    model: str,
    query_vector: list[float],
) -> list[tuple[int, float]] | None:
    """Rank saved report pages by their best chunk's cosine similarity.

    Return None when PostgreSQL cannot be used for this document, and an empty
    list when PostgreSQL is available but the report has no saved vectors.
    """
    url = _database_url()
    try:
        report_id = UUID(document_id)
    except ValueError:
        return None
    if not url:
        return None

    try:
        with psycopg.connect(url) as connection:
            rows = connection.execute(
                """SELECT page_number,
                          MAX(1 - (embedding <=> %s::vector)) AS similarity
                   FROM fie.report_chunks
                   WHERE document_id = %s AND embedding_model = %s
                   GROUP BY page_number
                   ORDER BY similarity DESC, page_number""",
                (_vector_text(query_vector), report_id, model),
            ).fetchall()
    except psycopg.Error as exc:
        raise VectorStoreUnavailableError(
            "Persistent vector search is unavailable; check the PostgreSQL vector store."
        ) from exc
    return [(page_number, float(similarity)) for page_number, similarity in rows]
