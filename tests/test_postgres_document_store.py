import os
from pathlib import Path
from typing import Any
from uuid import uuid4

import psycopg
import pytest
from pydantic import ValidationError

from app.services import postgres_document_store as postgres_store
from app.services.document_store import DocumentStoreUnavailableError, InMemoryDocumentStore
from app.services.financial_table_parser import FinancialTableRow, PositionedYearTable
from app.services.pdf_reader import PageText
from app.services.postgres_document_store import PostgresDocumentStore, _page_from_row
from app.storage import create_document_store

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")


class FakeCursor:
    def __init__(
        self,
        *,
        one: tuple[Any, ...] | None = None,
        many: list[tuple[Any, ...]] | None = None,
        rowcount: int = 1,
    ) -> None:
        self.one = one
        self.many = many or []
        self.rowcount = rowcount
        self.inserted: list[tuple[Any, ...]] = []

    def fetchone(self) -> tuple[Any, ...] | None:
        return self.one

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self.many

    def executemany(self, _query: str, rows: list[tuple[Any, ...]]) -> None:
        self.inserted = rows


class FakeConnection:
    def __init__(self, cursors: list[FakeCursor] | None = None) -> None:
        self.cursors = list(cursors or [])
        self.default_cursor = FakeCursor()
        self.queries: list[tuple[str, tuple[Any, ...] | None]] = []

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(
        self,
        query: str,
        parameters: tuple[Any, ...] | None = None,
    ) -> FakeCursor:
        self.queries.append((query, parameters))
        return self.cursors.pop(0) if self.cursors else self.default_cursor

    def cursor(self) -> FakeCursor:
        return self.default_cursor


def test_page_row_deserialization_validates_financial_tables() -> None:
    page = _page_from_row(
        1,
        "Net revenue was $100 million.",
        [
            {
                "page_number": 1,
                "years": ["2025"],
                "rows": [{"label": "Net revenue", "values_by_year": {"2025": "$ 100"}}],
                "unit_context": "(in millions)",
                "period_kind": "flow",
            }
        ],
    )

    assert page.year_tables[0].get_row("Net revenue") is not None
    assert page.year_tables[0].get_row("Net revenue").values_by_year == {"2025": "$ 100"}
    assert page.year_tables[0].period_kind == "flow"


def test_upload_directory_is_read_when_store_is_created(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("REPORT_UPLOAD_DIR", str(tmp_path))
    assert PostgresDocumentStore("unused").upload_dir == tmp_path.resolve()


def test_page_row_deserialization_backfills_statement_period_for_older_reports() -> None:
    page = _page_from_row(
        1,
        "Consolidated Balance Sheets\nSeptember 27, 2025",
        [
            {
                "page_number": 1,
                "years": ["2025"],
                "rows": [{"label": "Total assets", "values_by_year": {"2025": "$ 100"}}],
                "unit_context": "(in millions)",
            }
        ],
    )

    assert page.year_tables[0].period_kind == "point_in_time"


def test_page_row_deserialization_rejects_invalid_financial_tables() -> None:
    with pytest.raises(ValidationError):
        _page_from_row(1, "Invalid stored table", [{"page_number": "not a page"}])


def test_add_persists_pdf_and_extracted_pages(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(postgres_store, "UPLOAD_DIR", upload_dir)
    connection = FakeConnection()
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)
    table = PositionedYearTable(
        page_number=1,
        years=("2025",),
        rows=(FinancialTableRow("Total assets", {"2025": "$ 100"}),),
        period_kind="point_in_time",
    )

    report = PostgresDocumentStore("postgresql://test/test").add(
        filename="annual.pdf",
        pages=[PageText(1, "Net revenue was $100.", (table,))],
        company_name="Example Corp.",
        filing_type="10-K",
        fiscal_year="2025",
        pdf_contents=b"%PDF-1.7 test",
    )

    assert Path(report.file_path).read_bytes() == b"%PDF-1.7 test"
    assert report.company_name == "Example Corp."
    assert len(connection.queries) == 1
    assert len(connection.default_cursor.inserted) == 1
    assert connection.default_cursor.inserted[0][2] == "Net revenue was $100."
    assert connection.default_cursor.inserted[0][3].obj[0]["period_kind"] == "point_in_time"


def test_add_requires_original_pdf_bytes() -> None:
    with pytest.raises(ValueError, match="PDF bytes are required"):
        PostgresDocumentStore("postgresql://test/test").add("annual.pdf", [PageText(1, "Text")])


def test_add_removes_uploaded_file_if_database_insert_fails(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    monkeypatch.setattr(postgres_store, "UPLOAD_DIR", upload_dir)

    def fail_connect(_url: str) -> None:
        raise psycopg.OperationalError("database is offline")

    monkeypatch.setattr(postgres_store.psycopg, "connect", fail_connect)

    with pytest.raises(DocumentStoreUnavailableError, match="database is unavailable"):
        PostgresDocumentStore("postgresql://test/test").add(
            "annual.pdf",
            [PageText(1, "Text")],
            pdf_contents=b"%PDF-1.7 test",
        )
    assert list(upload_dir.iterdir()) == []


def test_get_reads_report_and_validated_page_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    report_id = uuid4()
    connection = FakeConnection(
        [
            FakeCursor(
                one=(
                    report_id,
                    "annual.pdf",
                    "/stored/annual.pdf",
                    "Example",
                    "10-K",
                    "2025",
                    None,
                    True,
                )
            ),
            FakeCursor(many=[(1, "Net revenue was $100.", [])]),
        ]
    )
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)

    loaded = PostgresDocumentStore("postgresql://test/test").get(str(report_id))

    assert loaded is not None
    assert loaded.filename == "annual.pdf"
    assert loaded.pages == [PageText(1, "Net revenue was $100.")]
    assert loaded.metadata_confirmed is True


def test_get_returns_none_for_invalid_or_missing_report(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection([FakeCursor(one=None)])
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)
    store = PostgresDocumentStore("postgresql://test/test")

    assert store.get("not-a-uuid") is None
    assert store.get(str(uuid4())) is None


def test_get_maps_database_errors_to_store_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_connect(_url: str) -> None:
        raise psycopg.OperationalError("database is offline")

    monkeypatch.setattr(postgres_store.psycopg, "connect", fail_connect)

    with pytest.raises(DocumentStoreUnavailableError):
        PostgresDocumentStore("postgresql://test/test").get(str(uuid4()))


def test_list_documents_returns_only_report_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    report_id = uuid4()
    connection = FakeConnection(
        [FakeCursor(many=[(report_id, "annual.pdf", 24, "Example", "10-K", "2025", None, True)])]
    )
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)

    reports = PostgresDocumentStore("postgresql://test/test").list_documents()

    assert len(reports) == 1
    assert reports[0].document_id == str(report_id)
    assert reports[0].page_count == 24
    assert reports[0].metadata_confirmed is True


def test_get_pdf_checks_upload_directory_and_reads_saved_bytes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    pdf_path = upload_dir / "saved.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 test")
    connection = FakeConnection([FakeCursor(one=("saved.pdf", str(pdf_path)))])
    monkeypatch.setattr(postgres_store, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)

    result = PostgresDocumentStore("postgresql://test/test").get_pdf(str(uuid4()))

    assert result == ("saved.pdf", b"%PDF-1.7 test")


def test_get_pdf_rejects_paths_outside_upload_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    outside_pdf = tmp_path / "outside.pdf"
    outside_pdf.write_bytes(b"%PDF-1.7 test")
    connection = FakeConnection([FakeCursor(one=("outside.pdf", str(outside_pdf)))])
    monkeypatch.setattr(postgres_store, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)

    assert PostgresDocumentStore("postgresql://test/test").get_pdf(str(uuid4())) is None


def test_delete_removes_the_pdf_only_from_the_upload_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    upload_dir = tmp_path / "uploads"
    upload_dir.mkdir()
    pdf_path = upload_dir / "saved.pdf"
    pdf_path.write_bytes(b"%PDF-1.7 test")
    connection = FakeConnection([FakeCursor(one=(str(pdf_path),))])
    monkeypatch.setattr(postgres_store, "UPLOAD_DIR", upload_dir)
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)

    assert PostgresDocumentStore("postgresql://test/test").delete(str(uuid4())) is True
    assert not pdf_path.exists()
    assert "DELETE FROM fie.reports" in connection.queries[1][0]


def test_delete_rejects_stored_path_outside_upload_directory(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    outside_pdf = tmp_path / "outside.pdf"
    outside_pdf.write_bytes(b"%PDF-1.7 test")
    connection = FakeConnection([FakeCursor(one=(str(outside_pdf),))])
    monkeypatch.setattr(postgres_store, "UPLOAD_DIR", tmp_path / "uploads")
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)

    with pytest.raises(DocumentStoreUnavailableError, match="outside the reports upload directory"):
        PostgresDocumentStore("postgresql://test/test").delete(str(uuid4()))
    assert len(connection.queries) == 1


def test_update_metadata_returns_none_when_report_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = FakeConnection([FakeCursor(rowcount=0)])
    monkeypatch.setattr(postgres_store.psycopg, "connect", lambda _url: connection)

    result = PostgresDocumentStore("postgresql://test/test").update_metadata(
        str(uuid4()), "Example", "10-K", "2025"
    )

    assert result is None


@pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="Set TEST_DATABASE_URL to run the PostgreSQL integration test.",
)
def test_report_and_page_data_survive_a_fresh_store_instance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(postgres_store, "UPLOAD_DIR", tmp_path)
    store = PostgresDocumentStore(TEST_DATABASE_URL)
    table = PositionedYearTable(
        page_number=1,
        years=("2025", "2024"),
        rows=(FinancialTableRow("Net revenue", {"2025": "$ 100", "2024": "$ 90"}),),
        unit_context="(in millions)",
    )
    report = store.add(
        filename="test-report.pdf",
        pages=[PageText(1, "Net revenue was $100 million.", (table,))],
        company_name="Example Corp.",
        filing_type="10-K",
        fiscal_year="2025",
        source_url="https://example.com/test-report.pdf",
        pdf_contents=b"%PDF-1.4 integration-test",
    )

    try:
        loaded = PostgresDocumentStore(TEST_DATABASE_URL).get(report.document_id)
        assert loaded is not None
        assert loaded.pages[0].text == "Net revenue was $100 million."
        assert loaded.pages[0].year_table is not None
        assert loaded.pages[0].year_table.get_row("Net revenue").values_by_year == {
            "2025": "$ 100",
            "2024": "$ 90",
        }
        assert Path(loaded.file_path).read_bytes() == b"%PDF-1.4 integration-test"
        summaries = PostgresDocumentStore(TEST_DATABASE_URL).list_documents()
        saved = next(item for item in summaries if item.document_id == report.document_id)
        assert saved.filename == "test-report.pdf"
        assert saved.page_count == 1
        assert saved.company_name == "Example Corp."
        assert store.get_pdf(report.document_id) == (
            "test-report.pdf",
            b"%PDF-1.4 integration-test",
        )
        assert (
            store.update_metadata(
                report.document_id, "Example Corp.", "10-K", "2025"
            ).metadata_confirmed
            is True
        )
        assert store.delete(report.document_id) is True
        assert PostgresDocumentStore(TEST_DATABASE_URL).get(report.document_id) is None
        assert not Path(report.file_path).exists()
    finally:
        with psycopg.connect(TEST_DATABASE_URL) as connection:
            connection.execute(
                "DELETE FROM fie.reports WHERE id = %s",
                (report.document_id,),
            )
        Path(report.file_path).unlink(missing_ok=True)


def test_scope_survives_storage_and_only_unambiguous_legacy_headings_are_used() -> None:
    from app.services.postgres_document_store import _page_from_row, _table_to_json

    raw = {"page_number": 1, "years": ["2025"], "rows": []}
    for heading, expected in [
        ("Consolidated Balance Sheets", "consolidated"),
        ("Segment: Retail", "segment: retail"),
        ("Financial results", None),
        ("Consolidated Balance Sheets\nSegment: Retail", None),
    ]:
        table = _page_from_row(1, heading, [raw]).year_tables[0]
        assert table.scope == expected
        saved = _page_from_row(1, "", [_table_to_json(table)])
        assert saved.year_tables[0].scope == expected
    mixed = _page_from_row(1, "Consolidated Balance Sheets", [raw, raw])
    assert all(table.scope is None for table in mixed.year_tables)


def test_store_selection_defaults_to_memory_and_preserves_a_configured_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert isinstance(create_document_store(), InMemoryDocumentStore)
    monkeypatch.setenv("DATABASE_URL", "postgresql://test-only")
    store = create_document_store()
    assert isinstance(store, PostgresDocumentStore)
    assert store.database_url == "postgresql://test-only"
