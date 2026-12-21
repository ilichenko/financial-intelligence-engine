from io import BytesIO

import pytest
from pypdf import PdfWriter

from app.services.pdf_reader import PdfReadError, extract_pdf_pages
from tests.pdf_helpers import make_text_pdf


def test_extracts_text_and_keeps_physical_page_numbers() -> None:
    contents = make_text_pdf(["Revenue grew by 12 percent.", "Operating costs rose by 5 percent."])

    pages = extract_pdf_pages(contents)

    assert [(page.page_number, page.text.strip()) for page in pages] == [
        (1, "Revenue grew by 12 percent."),
        (2, "Operating costs rose by 5 percent."),
    ]


def test_extracts_balance_sheet_as_point_in_time_measurement() -> None:
    contents = make_text_pdf(
        [
            "Example Inc.\nConsolidated Balance Sheets\n(in millions)\n"
            "2025 2024\nTotal assets $ 100 $ 90"
        ]
    )

    pages = extract_pdf_pages(contents)

    assert pages[0].year_table is not None
    assert pages[0].year_table.period_kind == "point_in_time"


def test_rejects_invalid_pdf_bytes() -> None:
    try:
        extract_pdf_pages(b"not a pdf")
    except PdfReadError as error:
        assert "could not be read" in str(error)
    else:
        raise AssertionError("Expected invalid PDF to raise PdfReadError")


def test_unsupported_layout_keeps_extracted_page_text(monkeypatch) -> None:
    def reject_layout(_page: object) -> None:
        raise ValueError("unsupported table layout")

    monkeypatch.setattr("app.services.pdf_reader.extract_positioned_text", reject_layout)

    pages = extract_pdf_pages(make_text_pdf(["Net revenue increased."]))

    assert pages[0].text.strip() == "Net revenue increased."
    assert pages[0].year_tables == ()


def test_rejects_pdfs_above_the_page_limit() -> None:
    writer = PdfWriter()
    for _ in range(501):
        writer.add_blank_page(width=100, height=100)
    contents = BytesIO()
    writer.write(contents)

    with pytest.raises(PdfReadError, match="page limit"):
        extract_pdf_pages(contents.getvalue())


def test_rejects_password_protected_pdfs() -> None:
    writer = PdfWriter()
    writer.add_blank_page(width=100, height=100)
    writer.encrypt("secret")
    contents = BytesIO()
    writer.write(contents)

    with pytest.raises(PdfReadError, match="Encrypted PDFs are not supported"):
        extract_pdf_pages(contents.getvalue())
