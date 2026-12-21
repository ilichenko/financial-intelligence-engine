"""Report storage contracts and in-memory implementation."""

from dataclasses import dataclass, replace
from typing import Protocol
from uuid import uuid4

from app.services.pdf_reader import PageText

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


class DocumentStoreUnavailableError(RuntimeError):
    """The configured persistent report store could not be reached."""


@dataclass(frozen=True)
class Document:
    """A report and its page-level text, tables and provenance."""

    document_id: str
    filename: str
    pages: list[PageText]
    company_name: str | None = None
    filing_type: str | None = None
    fiscal_year: str | None = None
    source_url: str | None = None
    metadata_confirmed: bool = False
    file_path: str | None = None


@dataclass(frozen=True)
class DocumentSummary:
    """Report details needed to show a saved report in the workspace."""

    document_id: str
    filename: str
    page_count: int
    company_name: str | None = None
    filing_type: str | None = None
    fiscal_year: str | None = None
    source_url: str | None = None
    metadata_confirmed: bool = False


class DocumentStore(Protocol):
    """Storage operations shared by the in-memory and PostgreSQL backends."""

    max_upload_bytes: int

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
        """Save the extracted pages and optional original PDF under a new ID."""
        ...

    def get(self, document_id: str) -> Document | None:
        """Return the report with its pages, or None for an unknown ID."""
        ...

    def delete(self, document_id: str) -> bool:
        """Remove the report and its PDF, returning whether it existed."""
        ...

    def get_pdf(self, document_id: str) -> tuple[str, bytes] | None:
        """Return the original filename and bytes when the PDF is available."""
        ...

    def list_documents(self) -> list[DocumentSummary]:
        """List metadata without returning report text."""
        ...

    def update_metadata(
        self,
        document_id: str,
        company_name: str,
        filing_type: str,
        fiscal_year: str,
    ) -> Document | None:
        """Replace filing labels and mark them as confirmed for an existing report."""
        ...


class InMemoryDocumentStore:
    """Keep extracted page text until this process exits."""

    max_upload_bytes = MAX_UPLOAD_BYTES

    def __init__(self) -> None:
        self._documents: dict[str, Document] = {}
        self._pdfs: dict[str, bytes] = {}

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
        """Save the extracted pages and optional original PDF under a new ID."""
        document = Document(
            document_id=str(uuid4()),
            filename=filename,
            pages=pages,
            company_name=company_name,
            filing_type=filing_type,
            fiscal_year=fiscal_year,
            source_url=source_url,
        )
        self._documents[document.document_id] = document
        if pdf_contents is not None:
            self._pdfs[document.document_id] = pdf_contents
        return document

    def get(self, document_id: str) -> Document | None:
        """Return the report with its pages, or None for an unknown ID."""
        return self._documents.get(document_id)

    def delete(self, document_id: str) -> bool:
        """Remove the report and its PDF, returning whether it existed."""
        self._pdfs.pop(document_id, None)
        return self._documents.pop(document_id, None) is not None

    def get_pdf(self, document_id: str) -> tuple[str, bytes] | None:
        """Return the original filename and bytes when the PDF is available."""
        document = self.get(document_id)
        contents = self._pdfs.get(document_id)
        if document is None or contents is None:
            return None
        return document.filename, contents

    def list_documents(self) -> list[DocumentSummary]:
        """List metadata without returning report text."""
        return [
            DocumentSummary(
                document_id=document.document_id,
                filename=document.filename,
                page_count=len(document.pages),
                company_name=document.company_name,
                filing_type=document.filing_type,
                fiscal_year=document.fiscal_year,
                source_url=document.source_url,
                metadata_confirmed=document.metadata_confirmed,
            )
            for document in self._documents.values()
        ]

    def update_metadata(
        self,
        document_id: str,
        company_name: str,
        filing_type: str,
        fiscal_year: str,
    ) -> Document | None:
        """Replace filing labels and mark them as confirmed for an existing report."""
        document = self.get(document_id)
        if document is None:
            return None
        updated = replace(
            document,
            company_name=company_name,
            filing_type=filing_type,
            fiscal_year=fiscal_year,
            metadata_confirmed=True,
        )
        self._documents[document_id] = updated
        return updated
