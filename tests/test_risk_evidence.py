from app.services.document_store import Document
from app.services.pdf_reader import PageText
from app.services.risk_evidence import risk_factor_pages, risk_mentions, risk_section_texts


def test_risk_section_skips_contents_clips_end_and_keeps_physical_pages() -> None:
    document = Document(
        document_id="example",
        filename="example.pdf",
        pages=[
            PageText(
                1,
                "Table of Contents\nItem 1A. Risk Factors\nThis is only the contents page.",
            ),
            PageText(
                7,
                "Item 1A. Risk Factors\n"
                "Supply interruptions may increase costs and delay product delivery.\n"
                "Too short.",
            ),
            PageText(
                8,
                "Continued risks could reduce customer demand across several markets.\n"
                "Item 2. Properties\nThis text is outside the risk section.",
            ),
        ],
    )

    section_pages = risk_section_texts(document)

    assert [page for page, _text in section_pages] == [7, 8]
    assert "This text is outside" not in section_pages[-1][1]
    assert risk_factor_pages(document) == {7, 8}
    assert risk_mentions(document) == [
        (7, "Supply interruptions may increase costs and delay product delivery."),
        (8, "Continued risks could reduce customer demand across several markets."),
    ]


def test_risk_evidence_is_empty_when_no_item_1a_exists() -> None:
    document = Document(
        document_id="no-risk-section",
        filename="no-risk-section.pdf",
        pages=[PageText(1, "A sentence mentioning risks does not define Item 1A.")],
    )

    assert risk_section_texts(document) == []
    assert risk_factor_pages(document) == set()
    assert risk_mentions(document) == []
