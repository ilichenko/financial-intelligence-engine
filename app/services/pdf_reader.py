"""Extract selectable text from each PDF page."""

from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError as PyPdfReadError

from app.services.financial_table_parser import (
    PositionedYearTable,
    annotate_statement_period_kind,
    extract_positioned_text,
    merge_statement_text_table,
    parse_positioned_year_tables,
    parse_reported_gross_margin_percentage,
    parse_statement_text_table,
)

MAX_PAGES = 500


@dataclass(frozen=True)
class PageText:
    """Text associated with a one-based physical PDF page number."""

    page_number: int
    text: str
    year_tables: tuple[PositionedYearTable, ...] = ()

    @property
    def year_table(self) -> PositionedYearTable | None:
        """Return the first parsed table for callers using the earlier API."""
        return self.year_tables[0] if self.year_tables else None


class PdfReadError(ValueError):
    """Raised when a PDF cannot be safely or usefully read."""


def extract_pdf_pages(contents: bytes) -> list[PageText]:
    """Extract text while preserving physical page numbers."""
    try:
        reader = PdfReader(BytesIO(contents), strict=True)
        if reader.is_encrypted:
            try:
                unlocked = reader.decrypt("")
            except Exception as exc:  # pypdf may expose several backend errors
                raise PdfReadError("Encrypted PDFs are not supported.") from exc
            if not unlocked:
                raise PdfReadError("Encrypted PDFs are not supported.")

        if len(reader.pages) > MAX_PAGES:
            raise PdfReadError(f"PDF exceeds the {MAX_PAGES}-page limit.")

        pages = []
        for index, page in enumerate(reader.pages):
            page_number = index + 1
            text = page.extract_text() or ""
            try:
                positioned_text = extract_positioned_text(page)
                year_tables = parse_positioned_year_tables(page_number, positioned_text)
                statement_table = parse_statement_text_table(page_number, text)
                if statement_table:
                    year_tables = merge_statement_text_table(year_tables, statement_table)
                gross_margin_table = parse_reported_gross_margin_percentage(page_number, text)
                if gross_margin_table:
                    year_tables = merge_statement_text_table(year_tables, gross_margin_table)
                year_tables = annotate_statement_period_kind(year_tables, text)
            except (IndexError, KeyError, TypeError, ValueError):
                # Layout parsing is an optional enhancement. Preserve ordinary
                # page-text reading if a PDF has an unsupported layout.
                year_tables = ()
            pages.append(
                PageText(
                    page_number=page_number,
                    text=text,
                    year_tables=year_tables,
                )
            )
        return pages
    except PdfReadError:
        raise
    except (PyPdfReadError, OSError, ValueError, KeyError) as exc:
        raise PdfReadError(
            "The PDF could not be read. Check that it is a valid, unencrypted PDF."
        ) from exc
