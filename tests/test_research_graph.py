from app.schemas.answers import SourceExcerpt
from app.services.document_store import InMemoryDocumentStore
from app.services.pdf_reader import PageText
from app.services.research_graph import build_research_graph, verify_node


def test_graph_retrieves_and_checks_report_excerpt() -> None:
    document = InMemoryDocumentStore().add(
        "report.pdf", [PageText(page_number=1, text="Revenue was 100 million in 2025.")]
    )
    result = build_research_graph().invoke({"document": document, "question": "Revenue in 2025"})
    assert result["verified_sources"]
    assert result["verified_sources"][0].page_number == 1
    assert result["findings"][0]["found_on_page"] is True
    assert result["requires_review"] is False
    assert result["remaining_steps"] == 0


def test_verify_node_rejects_missing_text_and_page() -> None:
    document = InMemoryDocumentStore().add(
        "report.pdf", [PageText(page_number=1, text="Revenue was 100 million.")]
    )
    result = verify_node(
        {
            "document": document,
            "sources": [
                SourceExcerpt(page_number=1, excerpt="Revenue was 200 million."),
                SourceExcerpt(page_number=2, excerpt="Revenue was 100 million."),
            ],
        }
    )
    assert result["verified_sources"] == []
    assert [finding["found_on_page"] for finding in result["findings"]] == [False, False]
    assert result["requires_review"] is True


def test_no_excerpts_requires_review() -> None:
    document = InMemoryDocumentStore().add("report.pdf", [])
    result = verify_node({"document": document, "question": "Revenue", "sources": []})
    assert result["requires_review"] is True
