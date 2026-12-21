from pathlib import Path

import pytest
from pypdf import PdfReader

from app.services.metadata_detection import suggest_report_metadata
from app.services.pdf_reader import PageText

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORTS = [
    (
        "documents/validation/lowes-fy2025-annual-report.pdf",
        "LOWE’S COMPANIES, INC.",
        "Annual report",
        "2025",
    ),
    (
        "documents/validation/target-fy2025-annual-report.pdf",
        "Target Corporation",
        "Annual report",
        "2025",
    ),
    (
        "documents/validation/starbucks-fy2025-annual-report.pdf",
        "Starbucks Corporation",
        "10-K",
        "2025",
    ),
    ("documents/development/2026-11-24/ibm-fy2025-annual-report.pdf", "IBM", "10-K", "2025"),
    (
        "documents/development/2026-11-24/oracle-fy2026-10k.pdf",
        "Oracle Corporation",
        "10-K",
        "2026",
    ),
    (
        "documents/development/2026-11-24/amd-fy2025-10k.pdf",
        "ADVANCED MICRO DEVICES, INC.",
        "10-K",
        "2025",
    ),
]


@pytest.mark.parametrize(
    ("relative_path", "expected_company", "expected_filing", "expected_year"), REPORTS
)
def test_suggests_company_and_fiscal_year_from_real_report_cover(
    relative_path: str, expected_company: str, expected_filing: str, expected_year: str
) -> None:
    reader = PdfReader(PROJECT_ROOT / relative_path)
    pages = [
        PageText(index + 1, page.extract_text() or "")
        for index, page in enumerate(reader.pages[:4])
    ]

    suggestions = suggest_report_metadata(pages)

    assert suggestions.company_name is not None
    assert suggestions.company_name.value.casefold() == expected_company.casefold()
    assert suggestions.company_name.page_number in range(1, 5)
    assert suggestions.filing_type is not None
    assert suggestions.filing_type.value == expected_filing
    assert suggestions.fiscal_year is not None
    assert suggestions.fiscal_year.value == expected_year
    assert suggestions.fiscal_year.page_number in range(1, 5)


def test_suggests_issuer_from_company_first_annual_report_title() -> None:
    suggestions = suggest_report_metadata(
        [
            PageText(1, "2025 Annual Report\nProviding critical infrastructure"),
            PageText(2, ""),
            PageText(3, "Cisco Annual Report 2025\nContents"),
        ]
    )

    assert suggestions.company_name is not None
    assert suggestions.company_name.value == "Cisco"
    assert suggestions.company_name.page_number == 3
