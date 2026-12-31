"""PostgreSQL-backed report storage for the local application."""

from __future__ import annotations

import logging
import os
from pathlib import Path
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb
from pydantic import TypeAdapter

from app.services.document_store import (
    MAX_UPLOAD_BYTES,
    Document,
    DocumentStoreUnavailableError,
    DocumentSummary,
)
from app.services.financial_table_parser import (
    PositionedYearTable,
    annotate_statement_period_kind,
)
from app.services.pdf_reader import PageText

UPLOAD_DIR = Path(__file__).resolve().parents[2] / "uploads"
_POSITIONED_TABLES_ADAPTER: TypeAdapter[list[PositionedYearTable]] = TypeAdapter(
    list[PositionedYearTable]
)
logger = logging.getLogger(__name__)


def _table_to_json(table: PositionedYearTable) -> dict[str, object]:
    return {
        "page_number": table.page_number,
        "years": list(table.years),
        "unit_context": table.unit_context,
        "period_kind": table.period_kind,
        "scope": table.scope,
        "rows": [
            {
                "label": row.label,
                "values_by_year": row.values_by_year,
                "percentages_by_year": row.percentages_by_year,
                "section": row.section,
            }
            for row in table.rows
        ],
    }


def _page_from_row(page_number: int, text: str, table_data: object) -> PageText:
    tables = tuple(_POSITIONED_TABLES_ADAPTER.validate_python(table_data))
    tables = annotate_statement_period_kind(tables, text)
    return PageText(page_number=page_number, text=text, year_tables=tables)


class PostgresDocumentStore:
    """Store report metadata and extracted pages in PostgreSQL."""

    max_upload_bytes = MAX_UPLOAD_BYTES

    def __init__(self, database_url: str) -> None:
        self.database_url = database_url
        self.upload_dir = Path(os.getenv("REPORT_UPLOAD_DIR", str(UPLOAD_DIR))).resolve()

    def add(
        self,
        filename: str,
        pages: list[PageText],
        company_name: str | None = None,
        filing_type: str | None = None,
        fiscal_year: str | None = None,
        source_url: str | None = None,
        pdf_contents: bytes | None = None,
    ) -> Document:
        """Persist the required PDF on disk and store its pages in PostgreSQL."""
        if pdf_contents is None:
            raise ValueError("The original PDF bytes are required for persistent storage.")

        document_id = str(uuid4())
        stored_path = self.upload_dir / f"{document_id}.pdf"
        self.upload_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        created = False
        try:
            # Publish the database row only after closing the unique file. This also
            # works on object-store mounts that do not support atomic rename.
            descriptor = os.open(stored_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            created = True
            with os.fdopen(descriptor, "wb") as stored_file:
                stored_file.write(pdf_contents)
            with psycopg.connect(self.database_url) as connection:
                connection.execute(
                    """INSERT INTO fie.reports (
                           id, filename, file_path, company_name, filing_type,
                           fiscal_year, source_url, page_count
                       ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                    (
                        document_id,
                        filename,
                        str(stored_path),
                        company_name,
                        filing_type,
                        fiscal_year,
                        source_url,
                        len(pages),
                    ),
                )
                connection.cursor().executemany(
                    """INSERT INTO fie.report_pages (
                           document_id, page_number, text, year_tables
                       ) VALUES (%s, %s, %s, %s)""",
                    [
                        (
                            document_id,
                            page.page_number,
                            page.text,
                            Jsonb([_table_to_json(table) for table in page.year_tables]),
                        )
                        for page in pages
                    ],
                )
        except Exception as exc:
            if created:
                stored_path.unlink(missing_ok=True)
            if isinstance(exc, psycopg.Error):
                raise DocumentStoreUnavailableError(
                    "The report database is unavailable; start PostgreSQL and retry."
                ) from exc
            raise

        return Document(
            document_id=document_id,
            filename=filename,
            pages=pages,
            company_name=company_name,
            filing_type=filing_type,
            fiscal_year=fiscal_year,
            source_url=source_url,
            file_path=str(stored_path),
        )

    def get(self, document_id: str) -> Document | None:
        """Reconstruct a saved report in physical page order."""
        try:
            report_id = UUID(document_id)
        except ValueError:
            return None

        try:
            with psycopg.connect(self.database_url) as connection:
                report = connection.execute(
                    """SELECT id, filename, file_path, company_name, filing_type,
                              fiscal_year, source_url, metadata_confirmed
                       FROM fie.reports WHERE id = %s""",
                    (report_id,),
                ).fetchone()
                if report is None:
                    return None
                page_rows = connection.execute(
                    """SELECT page_number, text, year_tables
                       FROM fie.report_pages WHERE document_id = %s
                       ORDER BY page_number""",
                    (report_id,),
                ).fetchall()
        except psycopg.Error as exc:
            raise DocumentStoreUnavailableError(
                "The report database is unavailable; start PostgreSQL and retry."
            ) from exc

        pages = [
            _page_from_row(page_number, text, year_tables)
            for page_number, text, year_tables in page_rows
        ]
        return Document(
            document_id=str(report[0]),
            filename=report[1],
            pages=pages,
            company_name=report[3],
            filing_type=report[4],
            fiscal_year=report[5],
            source_url=report[6],
            metadata_confirmed=report[7],
            file_path=report[2],
        )

    def list_documents(self) -> list[DocumentSummary]:
        """List report metadata without loading extracted page text."""
        try:
            with psycopg.connect(self.database_url) as connection:
                reports = connection.execute(
                    """SELECT id, filename, page_count, company_name, filing_type,
                              fiscal_year, source_url, metadata_confirmed
                       FROM fie.reports ORDER BY created_at DESC, id DESC"""
                ).fetchall()
        except psycopg.Error as exc:
            raise DocumentStoreUnavailableError(
                "The report database is unavailable; start PostgreSQL and retry."
            ) from exc
        return [
            DocumentSummary(
                document_id=str(report[0]),
                filename=report[1],
                page_count=report[2],
                company_name=report[3],
                filing_type=report[4],
                fiscal_year=report[5],
                source_url=report[6],
                metadata_confirmed=report[7],
            )
            for report in reports
        ]

    def delete(self, document_id: str) -> bool:
        """Delete the report and dependent rows, then remove its stored PDF."""
        try:
            report_id = UUID(document_id)
        except ValueError:
            return False
        try:
            with psycopg.connect(self.database_url) as connection:
                report = connection.execute(
                    "SELECT file_path FROM fie.reports WHERE id = %s",
                    (report_id,),
                ).fetchone()
                if report is None:
                    return False
                stored_path = Path(report[0])
                if stored_path.resolve().parent != self.upload_dir:
                    raise DocumentStoreUnavailableError(
                        "The stored PDF path is outside the reports upload directory."
                    )
                connection.execute("DELETE FROM fie.reports WHERE id = %s", (report_id,))
        except psycopg.Error as exc:
            raise DocumentStoreUnavailableError(
                "The report database is unavailable; start PostgreSQL and retry."
            ) from exc

        try:
            stored_path.unlink(missing_ok=True)
        except OSError:
            logger.warning("Could not remove stored PDF for deleted report %s", report_id)
        return True

    def get_pdf(self, document_id: str) -> tuple[str, bytes] | None:
        """Read the original file only from the report upload directory."""
        try:
            report_id = UUID(document_id)
        except ValueError:
            return None
        try:
            with psycopg.connect(self.database_url) as connection:
                report = connection.execute(
                    "SELECT filename, file_path FROM fie.reports WHERE id = %s",
                    (report_id,),
                ).fetchone()
        except psycopg.Error as exc:
            raise DocumentStoreUnavailableError(
                "The report database is unavailable; start PostgreSQL and retry."
            ) from exc
        if report is None:
            return None
        path = Path(report[1])
        if path.resolve().parent != self.upload_dir or not path.is_file():
            return None
        try:
            return report[0], path.read_bytes()
        except OSError as exc:
            raise DocumentStoreUnavailableError(
                "The stored PDF could not be read from the uploads directory."
            ) from exc

    def update_metadata(
        self,
        document_id: str,
        company_name: str,
        filing_type: str,
        fiscal_year: str,
    ) -> Document | None:
        """Confirm user-supplied filing labels and reload the saved report."""
        try:
            report_id = UUID(document_id)
        except ValueError:
            return None
        try:
            with psycopg.connect(self.database_url) as connection:
                result = connection.execute(
                    """UPDATE fie.reports
                       SET company_name = %s, filing_type = %s, fiscal_year = %s,
                           metadata_confirmed = TRUE
                       WHERE id = %s""",
                    (company_name, filing_type, fiscal_year, report_id),
                )
                if result.rowcount == 0:
                    return None
        except psycopg.Error as exc:
            raise DocumentStoreUnavailableError(
                "The report database is unavailable; start PostgreSQL and retry."
            ) from exc
        return self.get(document_id)
