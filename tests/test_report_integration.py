"""Authenticated report lifecycle across FastAPI, PostgreSQL, disk and pgvector."""

import os
from pathlib import Path

import psycopg
import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.services import postgres_document_store, vector_store
from app.services.postgres_document_store import PostgresDocumentStore
from app.storage import create_document_store
from tests.pdf_helpers import make_text_pdf


@pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="Requires a migrated test database")
def test_uploaded_report_survives_reload_and_deletion_clears_vectors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    url = os.environ["TEST_DATABASE_URL"]
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setenv("APP_USERNAME", "integration")
    monkeypatch.setenv("APP_PASSWORD", "test-only")
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "bm25")
    monkeypatch.setenv("AI_PROVIDER", "local")
    monkeypatch.setenv("LOCAL_BASE_URL", "http://127.0.0.1:1/v1")
    monkeypatch.setattr(postgres_document_store, "UPLOAD_DIR", tmp_path)
    monkeypatch.setattr(routes, "document_store", create_document_store())
    pdf = make_text_pdf(
        [
            "Example Inc.",
            "Consolidated Statements of Income\n(in millions)\n2025 2024\n"
            "Net sales $ 150 $ 100\nOperating income $ 10 $ 9",
        ]
    )
    with TestClient(app) as client:
        client.auth = ("integration", "test-only")
        response = client.post("/documents", files={"file": ("sample.pdf", pdf, "application/pdf")})
        assert response.status_code == 201
        key = response.json()["document_id"]
        path = f"/documents/{key}"
        try:
            monkeypatch.setattr(routes, "document_store", create_document_store())
            assert client.get(f"{path}/pdf").content == pdf
            facts = client.get(f"{path}/financial-facts").json()["facts"]
            assert facts[0]["scope"] == "consolidated"
            assert facts[0]["period_kind"] == "flow"
            assert facts[0]["raw_value"] == "$ 150"
            answer = client.post(
                f"{path}/questions", json={"question": "What were net sales in fiscal 2025?"}
            )
            assert answer.status_code == 200
            body = answer.json()
            assert body["found_evidence"] and "$150 million" in body["answer"]
            assert [(s["document_id"], s["page_number"]) for s in body["sources"]] == [(key, 2)]

            missing = client.post(
                f"{path}/questions", json={"question": "How many spaceships launched?"}
            )
            assert missing.status_code == 200
            assert missing.json()["status"] == "rejected"
            assert missing.json()["sources"] == []

            chunks = [(1, 0, "Example Inc.", [0.0, 1.0]), (2, 0, "Net sales", [1.0, 0.0])]
            assert vector_store.save_report_chunks(key, "fixture", chunks)
            assert vector_store.search_report_pages(key, "fixture", [1.0, 0.0]) == [
                (2, 1.0),
                (1, 0.0),
            ]
            assert vector_store.search_report_pages(key, "other", [1.0, 0.0]) == []
            assert client.delete(path).status_code == 204
            assert client.get(f"{path}/pdf").status_code == 404
            assert not list(tmp_path.iterdir())
            assert vector_store.search_report_pages(key, "fixture", [1.0, 0.0]) == []
            with psycopg.connect(url) as connection:
                assert not connection.execute(
                    "SELECT 1 FROM fie.report_pages WHERE document_id = %s", (key,)
                ).fetchall()
        finally:
            PostgresDocumentStore(url).delete(key)
