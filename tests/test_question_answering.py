import httpx
import pytest

from app.schemas.answers import SourceExcerpt
from app.services import question_answering as qa
from app.services.document_store import Document
from app.services.pdf_reader import PageText
from app.services.question_answering import (
    RetrievalProviderError,
    ScoredSource,
    _cosine_similarity,
    _embedding_chunks,
    _make_excerpt,
    _ollama_embed,
    _page_embeddings,
    _priority_financial_table_pages,
    _retrieval_query_terms,
    _retrieve_bm25_scored_sources,
    _retrieve_vector_scored_sources,
    _semantic_page_scores,
    _tokens,
    retrieve_scored_sources,
    retrieve_sources,
)
from app.services.vector_store import VectorStoreUnavailableError


@pytest.fixture(autouse=True)
def use_bm25_by_default(monkeypatch) -> None:
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "bm25")


def test_priority_pages_find_explicit_company_operated_revenue_share() -> None:
    document = Document(
        document_id="starbucks",
        filename="annual-report.pdf",
        pages=[
            PageText(
                page_number=11,
                text=(
                    "Revenue from company-operated stores accounted for 83% of "
                    "total net revenues during fiscal 2025."
                ),
            ),
            PageText(
                page_number=34,
                text="Consolidated results of operations (in millions) Total net revenues.",
            ),
        ],
    )

    assert _priority_financial_table_pages(
        document,
        "What share of total net revenues came from company-operated stores in fiscal 2025?",
    ) == [11]


def test_ranks_page_with_distinctive_query_term_first() -> None:
    document = Document(
        document_id="example",
        filename="annual-report.pdf",
        pages=[
            PageText(
                page_number=1,
                text="Revenue was stable. Operating expenses were also stable.",
            ),
            PageText(
                page_number=2,
                text="Operating expenses increased after a restructuring charge.",
            ),
        ],
    )

    sources = retrieve_sources(document, "operating expenses restructuring charge")

    assert sources[0].page_number == 2
    assert "restructuring charge" in sources[0].excerpt


def test_store_count_paraphrase_retrieves_total_store_count_table() -> None:
    document = Document(
        document_id="store-count",
        filename="annual-report.pdf",
        pages=[
            PageText(
                page_number=1,
                text="We operate stores across the country and operate stores in many regions.",
            ),
            PageText(
                page_number=2,
                text="At February 1, 2026, our total store count was 2,359.",
            ),
        ],
    )

    sources = _retrieve_bm25_scored_sources(
        document,
        "How many stores did the company operate at February 1, 2026?",
        limit=2,
    )

    assert sources[0].source.page_number == 2
    assert {"count", "total"}.issubset(
        _retrieval_query_terms("How many stores did the company operate?")
    )


def test_long_page_excerpt_keeps_nearby_table_headers() -> None:
    text = (
        "USD millions Year ended December 31, 2025 "
        + "context " * 12
        + "Total net revenue was 182,447. "
        + "supporting detail " * 340
    )

    excerpt = _make_excerpt(text, ["revenue"])

    assert "USD millions" in excerpt
    assert "Total net revenue was 182,447" in excerpt


def test_cosine_similarity_handles_matching_and_opposite_vectors() -> None:
    assert _cosine_similarity([1.0, 0.0], [1.0, 0.0]) == 1.0
    assert _cosine_similarity([1.0, 0.0], [-1.0, 0.0]) == -1.0


def test_cosine_similarity_returns_zero_for_incompatible_or_zero_vectors() -> None:
    assert _cosine_similarity([1.0], [1.0, 0.0]) == 0.0
    assert _cosine_similarity([0.0, 0.0], [1.0, 0.0]) == 0.0


def test_hybrid_retrieval_fuses_bm25_and_semantic_ranks(monkeypatch) -> None:
    import app.services.question_answering as qa

    document = Document(
        document_id="hybrid",
        filename="annual-report.pdf",
        pages=[
            PageText(page_number=1, text="Keyword match on profit."),
            PageText(page_number=2, text="Earnings improved in the year."),
            PageText(page_number=3, text="Costs changed during the year."),
            PageText(page_number=4, text="Cash flow statement."),
        ],
    )
    bm25_sources = [
        ScoredSource(SourceExcerpt(page_number=1, excerpt="Keyword match on profit."), 3.0),
        ScoredSource(SourceExcerpt(page_number=2, excerpt="Earnings improved in the year."), 2.0),
        ScoredSource(SourceExcerpt(page_number=3, excerpt="Costs changed during the year."), 1.0),
        ScoredSource(SourceExcerpt(page_number=4, excerpt="Cash flow statement."), 0.5),
    ]
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "hybrid")
    monkeypatch.setattr(
        qa,
        "_retrieve_bm25_scored_sources",
        lambda document, question, limit: bm25_sources,
    )
    monkeypatch.setattr(
        qa,
        "_page_embeddings",
        lambda document, model: {
            1: [[0.1, 0.9]],
            2: [
                [0.0, 1.0],
                [0.9, 0.1],
            ],
            3: [[0.3, 0.7]],
            4: [[0.0, 1.0]],
        },
    )
    monkeypatch.setattr(qa, "_ollama_embed", lambda texts, model: [[1.0, 0.0]])

    result = retrieve_scored_sources(document, "What were earnings?")

    assert result[0].source.page_number == 2
    assert "Earnings improved" in result[0].source.excerpt


def test_tokens_normalize_plural_forms_and_remove_stop_words() -> None:
    assert _tokens("How were revenues and costs?") == ["revenue", "cost"]


def test_long_excerpt_without_matching_terms_returns_a_bounded_prefix() -> None:
    text = "report " * 1000

    assert _make_excerpt(text, ["missing"]) == "report " * 171 + "report "[:3]


def test_long_excerpt_keeps_best_window_when_query_term_exceeds_window_limit() -> None:
    text = "start " + ("x" * 1201) + " end " + "tail " * 1300

    excerpt = _make_excerpt(text, ["x" * 1201])

    assert excerpt.startswith("start")
    assert excerpt.endswith("…")


def test_long_excerpt_keeps_two_separate_matching_windows() -> None:
    text = "first " + "context " * 400 + "second " + "tail " * 700

    excerpt = _make_excerpt(text, ["first", "second"])

    assert "first" in excerpt
    assert "second" in excerpt
    assert "separate passage" in excerpt


def test_embedding_chunks_split_long_pages_and_skip_blank_pages() -> None:
    document = Document(
        document_id="chunks",
        filename="annual.pdf",
        pages=[PageText(1, "x" * 2000), PageText(2, "  ")],
    )

    assert _embedding_chunks(document) == [
        (1, 0, "x" * 1800),
        (1, 1, "x" * 450),
    ]


def test_ollama_embed_batches_requests_and_strips_base_url_slash(monkeypatch) -> None:
    calls: list[tuple[str, dict[str, object]]] = []

    class Response:
        def __init__(self, count: int) -> None:
            self.count = count

        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, list[list[float]]]:
            return {"embeddings": [[1.0] for _ in range(self.count)]}

    class Client:
        def __init__(self, timeout: float) -> None:
            assert timeout == 180.0

        def __enter__(self) -> "Client":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def post(self, url: str, *, json: dict[str, object]) -> Response:
            calls.append((url, json))
            return Response(len(json["input"]))

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://ollama.test/")
    monkeypatch.setattr(qa.httpx, "Client", Client)

    vectors = _ollama_embed(["text"] * 65, "embed-model")

    assert len(vectors) == 65
    assert [len(call[1]["input"]) for call in calls] == [64, 1]
    assert all(call[0] == "http://ollama.test/api/embed" for call in calls)


@pytest.mark.parametrize("response_payload", [{}, {"embeddings": []}, {"embeddings": [[]]}])
def test_ollama_embed_rejects_incomplete_responses(monkeypatch, response_payload) -> None:
    class Response:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return response_payload

    class Client:
        def __init__(self, timeout: float) -> None:
            pass

        def __enter__(self) -> "Client":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def post(self, _url: str, *, json: dict[str, object]) -> Response:
            return Response()

    monkeypatch.setattr(qa.httpx, "Client", Client)

    with pytest.raises(RetrievalProviderError):
        _ollama_embed(["question"], "embed-model")


def test_ollama_embed_wraps_http_errors(monkeypatch) -> None:
    class Client:
        def __init__(self, timeout: float) -> None:
            pass

        def __enter__(self) -> "Client":
            return self

        def __exit__(self, *_args: object) -> None:
            return None

        def post(self, _url: str, *, json: dict[str, object]) -> None:
            raise httpx.ConnectError("offline")

    monkeypatch.setattr(qa.httpx, "Client", Client)

    with pytest.raises(RetrievalProviderError, match="configured Ollama server"):
        _ollama_embed(["question"], "embed-model")


def test_page_embeddings_reuses_matching_persisted_vectors(monkeypatch) -> None:
    document = Document("persisted", "annual.pdf", [PageText(1, "Revenue grew.")])
    monkeypatch.setattr(qa, "load_report_chunks", lambda *_args: {1: [[0.2, 0.8]]})
    monkeypatch.setattr(
        qa,
        "_ollama_embed",
        lambda *_args: pytest.fail("stored vectors should avoid re-embedding"),
    )
    qa._PAGE_EMBEDDING_CACHE.clear()

    assert _page_embeddings(document, "embed-model") == {1: [[0.2, 0.8]]}
    assert _page_embeddings(document, "embed-model") == {1: [[0.2, 0.8]]}


def test_page_embeddings_creates_and_persists_missing_vectors(monkeypatch) -> None:
    document = Document("fresh", "annual.pdf", [PageText(1, "Revenue grew.")])
    saved: list[object] = []
    monkeypatch.setattr(qa, "load_report_chunks", lambda *_args: None)
    monkeypatch.setattr(qa, "_ollama_embed", lambda texts, _model: [[0.5, 0.5] for _ in texts])
    monkeypatch.setattr(qa, "save_report_chunks", lambda *args: saved.extend(args[2]) or True)
    qa._PAGE_EMBEDDING_CACHE.clear()

    vectors = _page_embeddings(document, "embed-model")

    assert vectors == {1: [[0.5, 0.5]]}
    assert saved == [(1, 0, "Revenue grew.", [0.5, 0.5])]


def test_page_embeddings_wraps_persistence_failure(monkeypatch) -> None:
    document = Document("save-failure", "annual.pdf", [PageText(1, "Revenue grew.")])
    monkeypatch.setattr(qa, "load_report_chunks", lambda *_args: None)
    monkeypatch.setattr(qa, "_ollama_embed", lambda *_args: [[0.5, 0.5]])

    def fail_save(*_args: object) -> None:
        raise VectorStoreUnavailableError("offline")

    monkeypatch.setattr(qa, "save_report_chunks", fail_save)
    qa._PAGE_EMBEDDING_CACHE.clear()

    with pytest.raises(RetrievalProviderError, match="offline"):
        _page_embeddings(document, "embed-model")


@pytest.mark.parametrize("operation", ["load", "match", "search"])
def test_semantic_page_search_wraps_vector_store_failures(monkeypatch, operation) -> None:
    document = Document("semantic", "annual.pdf", [PageText(1, "Revenue grew.")])

    def fail(*_args: object) -> None:
        raise VectorStoreUnavailableError("offline")

    monkeypatch.setattr(qa, "_ollama_embed", lambda *_args: [[1.0]])
    if operation == "load":
        monkeypatch.setattr(qa, "report_chunks_match", lambda *_args: False)
        monkeypatch.setattr(qa, "load_report_chunks", fail)
    elif operation == "match":
        monkeypatch.setattr(qa, "report_chunks_match", fail)
    else:
        monkeypatch.setattr(qa, "report_chunks_match", lambda *_args: True)
        monkeypatch.setattr(qa, "search_report_pages", fail)

    with pytest.raises(RetrievalProviderError, match="offline"):
        _semantic_page_scores(document, "revenue", "embed-model")


def test_semantic_search_uses_persisted_page_scores(monkeypatch) -> None:
    document = Document("stored-search", "annual.pdf", [PageText(1, "Revenue grew.")])
    monkeypatch.setattr(qa, "report_chunks_match", lambda *_args: True)
    monkeypatch.setattr(qa, "_ollama_embed", lambda *_args: [[1.0, 0.0]])
    monkeypatch.setattr(qa, "search_report_pages", lambda *_args: [(1, 0.9)])
    monkeypatch.setattr(
        qa, "_page_embeddings", lambda *_args: pytest.fail("stored search should be used")
    )

    assert _semantic_page_scores(document, "revenue", "embed-model") == [(1, 0.9)]


def test_semantic_search_loads_saved_vectors_when_page_search_has_no_result(
    monkeypatch,
) -> None:
    document = Document("stored-fallback", "annual.pdf", [PageText(1, "Revenue grew.")])
    monkeypatch.setattr(qa, "report_chunks_match", lambda *_args: True)
    monkeypatch.setattr(qa, "_ollama_embed", lambda *_args: [[1.0, 0.0]])
    monkeypatch.setattr(qa, "search_report_pages", lambda *_args: None)
    monkeypatch.setattr(qa, "_page_embeddings", lambda *_args: {1: [[1.0, 0.0]]})

    assert _semantic_page_scores(document, "revenue", "embed-model") == [(1, 1.0)]


def test_semantic_search_falls_back_to_in_memory_cosine_scores(monkeypatch) -> None:
    document = Document(
        "local-search",
        "annual.pdf",
        [PageText(1, "Revenue grew."), PageText(2, "Costs grew.")],
    )
    monkeypatch.setattr(qa, "report_chunks_match", lambda *_args: False)
    monkeypatch.setattr(qa, "_page_embeddings", lambda *_args: {1: [[0.0, 1.0]], 2: [[1.0, 0.0]]})
    monkeypatch.setattr(qa, "_ollama_embed", lambda *_args: [[1.0, 0.0]])
    monkeypatch.setattr(qa, "search_report_pages", lambda *_args: None)

    assert _semantic_page_scores(document, "revenue", "embed-model") == [(2, 1.0), (1, 0.0)]


def test_vector_retrieval_checks_limit_and_returns_semantic_results(monkeypatch) -> None:
    document = Document("vector", "annual.pdf", [PageText(1, "Revenue grew.")])
    monkeypatch.setattr(qa, "_semantic_page_scores", lambda *_args: [(1, 0.8)])

    assert _retrieve_vector_scored_sources(document, "revenue", limit=1)[0].score == 0.8
    with pytest.raises(ValueError, match="limit must be at least 1"):
        _retrieve_vector_scored_sources(document, "revenue", limit=0)


def test_vector_provider_dispatches_through_public_retrieval_function(monkeypatch) -> None:
    document = Document("vector-provider", "annual.pdf", [PageText(1, "Revenue grew.")])
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "vector")
    monkeypatch.setattr(qa, "_semantic_page_scores", lambda *_args: [(1, 0.8)])

    assert retrieve_scored_sources(document, "revenue")[0].source.page_number == 1


def test_retrieval_rejects_unknown_provider_and_zero_limit(monkeypatch) -> None:
    document = Document("empty", "annual.pdf", [])
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "unknown")
    with pytest.raises(ValueError, match="RETRIEVAL_PROVIDER"):
        retrieve_scored_sources(document, "revenue", limit=1)
    with pytest.raises(ValueError, match="limit must be at least 1"):
        _retrieve_bm25_scored_sources(document, "revenue", limit=0)


def test_bm25_returns_no_sources_for_a_question_without_search_terms() -> None:
    document = Document("stop-words", "annual.pdf", [PageText(1, "Revenue grew.")])

    assert _retrieve_bm25_scored_sources(document, "What is it?") == []


def test_financial_table_page_priorities_cover_income_cash_flow_and_geography() -> None:
    document = Document(
        "priority",
        "annual.pdf",
        [
            PageText(1, "Consolidated statements of earnings. Revenue and operating expenses."),
            PageText(2, "Consolidated statements of cash flows. Investing activities."),
            PageText(3, "Information by geographic area includes Germany sales."),
        ],
    )

    assert _priority_financial_table_pages(
        document,
        "What were revenue, cash flows, and Germany sales?",
    ) == [1, 2, 3]


def test_hybrid_retrieval_keeps_priority_statement_page_without_search_score(monkeypatch) -> None:
    document = Document(
        "priority-only",
        "annual.pdf",
        [
            PageText(1, "Consolidated statements of earnings: Revenue and net income."),
            PageText(2, "Narrative about the company's products."),
        ],
    )
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "hybrid")
    monkeypatch.setattr(qa, "_retrieve_bm25_scored_sources", lambda *_args, **_kwargs: [])
    monkeypatch.setattr(qa, "_semantic_page_scores", lambda *_args: [])

    result = retrieve_scored_sources(document, "What was revenue?")

    assert [item.source.page_number for item in result] == [1]
    assert result[0].score == 0.0


def test_embedding_cache_evicts_the_oldest_report_after_its_limit(monkeypatch) -> None:
    monkeypatch.setattr(qa, "load_report_chunks", lambda *_args: {1: [[0.1, 0.9]]})
    qa._PAGE_EMBEDDING_CACHE.clear()
    documents = [
        Document(f"cache-{index}", "annual.pdf", [PageText(1, f"Revenue {index}.")])
        for index in range(9)
    ]

    for document in documents:
        _page_embeddings(document, "embed-model")

    assert len(qa._PAGE_EMBEDDING_CACHE) == 8
    assert all(key[0] != "cache-0" for key in qa._PAGE_EMBEDDING_CACHE)


def test_generated_embedding_cache_evicts_the_oldest_report(monkeypatch) -> None:
    monkeypatch.setattr(qa, "load_report_chunks", lambda *_args: None)
    monkeypatch.setattr(qa, "_ollama_embed", lambda *_args: [[0.1, 0.9]])
    monkeypatch.setattr(qa, "save_report_chunks", lambda *_args: True)
    qa._PAGE_EMBEDDING_CACHE.clear()
    documents = [
        Document(f"generated-{index}", "annual.pdf", [PageText(1, f"Revenue {index}.")])
        for index in range(9)
    ]

    for document in documents:
        _page_embeddings(document, "embed-model")

    assert len(qa._PAGE_EMBEDDING_CACHE) == 8
    assert all(key[0] != "generated-0" for key in qa._PAGE_EMBEDDING_CACHE)
