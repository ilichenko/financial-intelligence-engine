from contextlib import nullcontext
from uuid import uuid4

import psycopg
import pytest

from app.services import vector_store
from app.services.vector_store import VectorStoreUnavailableError


class FakeCursor:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self.rows = rows
        self.inserted: list[tuple[object, ...]] = []

    def fetchall(self) -> list[tuple[object, ...]]:
        return self.rows

    def executemany(self, _query: str, rows: list[tuple[object, ...]]) -> None:
        self.inserted = rows


class FakeConnection:
    def __init__(self, rows: list[tuple[object, ...]]) -> None:
        self.cursor_result = FakeCursor(rows)
        self.executed: list[tuple[str, tuple[object, ...] | None]] = []

    def __enter__(self) -> "FakeConnection":
        return self

    def __exit__(self, *_args: object) -> None:
        return None

    def execute(self, query: str, parameters: tuple[object, ...] | None = None) -> FakeCursor:
        self.executed.append((query, parameters))
        return self.cursor_result

    def cursor(self) -> FakeCursor:
        return self.cursor_result

    def transaction(self):
        return nullcontext()


def _use_connection(
    monkeypatch: pytest.MonkeyPatch,
    rows: list[tuple[object, ...]],
) -> FakeConnection:
    connection = FakeConnection(rows)
    monkeypatch.setenv("DATABASE_URL", "postgresql://test/test")
    monkeypatch.setattr(vector_store.psycopg, "connect", lambda _url: connection)
    return connection


def test_vector_text_requires_finite_nonempty_values() -> None:
    assert vector_store._vector_text([0.25, -0.5]) == "[0.25,-0.5]"
    for values in ([], [float("nan")], [float("inf")]):
        with pytest.raises(ValueError, match="finite numeric values"):
            vector_store._vector_text(values)


def test_load_report_chunks_groups_vectors_by_page(monkeypatch: pytest.MonkeyPatch) -> None:
    chunks = [(2, 0, "first"), (2, 1, "second"), (4, 0, "third")]
    _use_connection(
        monkeypatch,
        [
            (2, 0, "first", "[0.1, 0.2]"),
            (2, 1, "second", "[0.3, 0.4]"),
            (4, 0, "third", "[1.0]"),
        ],
    )

    assert vector_store.load_report_chunks(str(uuid4()), "embed-v1", chunks) == {
        2: [[0.1, 0.2], [0.3, 0.4]],
        4: [[1.0]],
    }


@pytest.mark.parametrize(
    "rows",
    [
        [(1, 0, "stale text", "[0.1]")],
        [(1, 0, "text", "invalid")],
        [(1, 0, "text", "[]")],
        [(1, 0, "text", "[NaN]")],
        [(1, 0, "text", "[1, null]")],
    ],
)
def test_load_report_chunks_rejects_stale_or_invalid_vectors(
    monkeypatch: pytest.MonkeyPatch,
    rows: list[tuple[object, ...]],
) -> None:
    _use_connection(monkeypatch, rows)

    assert vector_store.load_report_chunks(str(uuid4()), "embed-v1", [(1, 0, "text")]) is None


def test_load_and_match_report_chunks_return_none_without_store_or_valid_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert vector_store.load_report_chunks("invalid", "embed-v1", []) is None
    assert vector_store.report_chunks_match("invalid", "embed-v1", []) is None
    assert vector_store.load_report_chunks(str(uuid4()), "embed-v1", []) is None
    assert vector_store.report_chunks_match(str(uuid4()), "embed-v1", []) is None


def test_report_chunks_match_compares_page_index_and_exact_text(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    chunks = [(1, 0, "exact text")]
    _use_connection(monkeypatch, chunks)

    assert vector_store.report_chunks_match(str(uuid4()), "embed-v1", chunks) is True
    assert vector_store.report_chunks_match(str(uuid4()), "embed-v1", [(1, 0, "changed")]) is False


def test_save_replaces_model_chunks_with_serialized_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connection = _use_connection(monkeypatch, [])
    chunks = [(1, 0, "text", [0.1, 0.2])]

    assert vector_store.save_report_chunks(str(uuid4()), "embed-v1", chunks) is True
    assert "DELETE FROM fie.report_chunks" in connection.executed[0][0]
    assert connection.cursor_result.inserted[0][2:] == (0, "text", "embed-v1", "[0.1,0.2]")


def test_save_returns_false_without_postgres_and_rejects_invalid_vectors(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert vector_store.save_report_chunks(str(uuid4()), "embed-v1", []) is False
    assert vector_store.save_report_chunks("invalid", "embed-v1", []) is False

    monkeypatch.setenv("DATABASE_URL", "postgresql://test/test")
    with pytest.raises(ValueError, match="finite numeric values"):
        vector_store.save_report_chunks(str(uuid4()), "embed-v1", [(1, 0, "text", [float("nan")])])


def test_search_report_pages_returns_similarity_order(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_connection(monkeypatch, [(3, "0.9"), (1, "0.75")])

    assert vector_store.search_report_pages(str(uuid4()), "embed-v1", [0.1, 0.2]) == [
        (3, 0.9),
        (1, 0.75),
    ]


def test_search_returns_none_without_store_and_empty_list_for_no_matches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    assert vector_store.search_report_pages("invalid", "embed-v1", [1.0]) is None
    assert vector_store.search_report_pages(str(uuid4()), "embed-v1", [1.0]) is None

    _use_connection(monkeypatch, [])
    assert vector_store.search_report_pages(str(uuid4()), "embed-v1", [1.0]) == []


@pytest.mark.parametrize("operation", ["load", "match", "save", "search"])
def test_database_errors_use_domain_exception(
    monkeypatch: pytest.MonkeyPatch,
    operation: str,
) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://test/test")

    def fail_connect(_url: str) -> None:
        raise psycopg.OperationalError("offline")

    monkeypatch.setattr(vector_store.psycopg, "connect", fail_connect)
    document_id = str(uuid4())
    with pytest.raises(VectorStoreUnavailableError):
        if operation == "load":
            vector_store.load_report_chunks(document_id, "embed-v1", [])
        elif operation == "match":
            vector_store.report_chunks_match(document_id, "embed-v1", [])
        elif operation == "save":
            vector_store.save_report_chunks(document_id, "embed-v1", [])
        else:
            vector_store.search_report_pages(document_id, "embed-v1", [1.0])
