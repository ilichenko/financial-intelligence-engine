"""Local, read-only MCP access to saved financial reports."""

import os

from dotenv import load_dotenv
from mcp.server.fastmcp import FastMCP
from mcp.types import ToolAnnotations
from pydantic import BaseModel

from app.schemas.answers import DocumentFinancialFactsResponse
from app.services.document_store import DocumentStore
from app.services.financial_fact_extraction import extract_structured_financial_facts
from app.storage import create_document_store

server = FastMCP("Financial Intelligence Engine")


class SavedReport(BaseModel):
    """Only the metadata needed to select a report."""

    document_id: str
    company_name: str | None
    filing_type: str | None
    fiscal_year: str | None
    page_count: int


def _saved_store() -> DocumentStore:
    """Require the same persistent storage used by the web app."""
    if not os.getenv("DATABASE_URL"):
        raise RuntimeError("Set DATABASE_URL to share saved reports with the web app.")
    return create_document_store()


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def list_saved_reports() -> list[SavedReport]:
    """List saved reports and their IDs. Missing labels are null. No reports returns []."""
    return [
        SavedReport.model_validate(report, from_attributes=True)
        for report in _saved_store().list_documents()
    ]


@server.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
def get_financial_facts(document_id: str) -> DocumentFinancialFactsResponse:
    """Get reported cells using an ID from list_saved_reports.

    Includes raw values, period labels, printed units and physical PDF pages.
    No recognized facts returns facts=[]. An unknown ID returns a tool error.
    These are extracted reported cells, not independently verified calculations.
    """
    document = _saved_store().get(document_id)
    if document is None:
        raise ValueError("Report not found. Use an ID returned by list_saved_reports.")
    return DocumentFinancialFactsResponse(
        document_id=document.document_id,
        filename=document.filename,
        facts=extract_structured_financial_facts(document),
    )


if __name__ == "__main__":
    load_dotenv()
    server.run(transport="stdio")
