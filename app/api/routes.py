"""HTTP endpoints for uploading reports and asking questions."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from urllib.parse import quote

from dotenv import load_dotenv
from fastapi import APIRouter, File, Form, HTTPException, Response, UploadFile, status
from fastapi.responses import StreamingResponse
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from app.schemas.answers import (
    AnswerRequest,
    DiscoveredFiling,
    DocumentFinancialFactsResponse,
    DocumentFinancialTablesResponse,
    DocumentListItem,
    DocumentResponse,
    ErrorResponse,
    ExtractedFinancialRow,
    ExtractedFinancialTable,
    ImportReportRequest,
    ResearchRequest,
    ResearchResponse,
    UpdateDocumentMetadataRequest,
)
from app.schemas.research_workflow import ResearchAnswerResponse
from app.services.financial_fact_extraction import extract_structured_financial_facts
from app.services.metadata_detection import suggest_report_metadata
from app.services.model_usage import collect_model_usage
from app.services.observability import timed
from app.services.pdf_reader import PdfReadError, extract_pdf_pages
from app.services.progress import listener
from app.services.reconciliation import Reconciliation, reconcile
from app.services.report_fetcher import ReportFetchError, fetch_report_pdf
from app.services.research import research_document, research_reports
from app.services.sec_filings import FilingSearchError, search_annual_filings
from app.services.snapshots import RunRequest, Snapshot, capture, pdf_hash, replay
from app.storage import create_document_store

load_dotenv()
router = APIRouter()
document_store = create_document_store()


@router.get("/reports/search", response_model=list[DiscoveredFiling], tags=["reports"])
async def search_reports(q: str) -> list[DiscoveredFiling]:
    """Discover annual filings on EDGAR; PDF conversion remains a user step."""
    try:
        return [
            DiscoveredFiling.model_validate(filing) for filing in await search_annual_filings(q)
        ]
    except FilingSearchError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/documents", response_model=list[DocumentListItem], tags=["documents"])
def list_documents() -> list[DocumentListItem]:
    """List saved report details without returning extracted report text."""
    return [
        DocumentListItem.model_validate(document, from_attributes=True)
        for document in document_store.list_documents()
    ]


@router.delete(
    "/documents/{document_id}", status_code=status.HTTP_204_NO_CONTENT, tags=["documents"]
)
def delete_document(document_id: str) -> Response:
    """Permanently remove a report, its extracted pages, and its stored PDF."""
    if not document_store.delete(document_id):
        raise HTTPException(status_code=404, detail="Document not found.")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@router.get("/documents/{document_id}/pdf", tags=["documents"])
def get_document_pdf(document_id: str) -> Response:
    """Return the exact uploaded PDF for direct page-level citation review."""
    pdf = document_store.get_pdf(document_id)
    if pdf is None:
        raise HTTPException(status_code=404, detail="Stored PDF not found.")
    filename, contents = pdf
    return Response(
        content=contents,
        media_type="application/pdf",
        headers={"Content-Disposition": f"inline; filename*=UTF-8''{quote(filename, safe='')}"},
    )


@router.post(
    "/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
async def upload_document(
    file: UploadFile = File(...),
    company_name: str | None = Form(default=None, max_length=160),
    filing_type: str | None = Form(default=None, max_length=80),
    fiscal_year: str | None = Form(default=None, pattern=r"^(19|20)\d{2}$"),
) -> DocumentResponse:
    """Extract a PDF into page-preserving text and store it with the configured backend."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=415, detail="Upload a file with a .pdf extension.")

    contents = await file.read(document_store.max_upload_bytes + 1)
    await file.close()
    if len(contents) > document_store.max_upload_bytes:
        raise HTTPException(status_code=413, detail="PDF exceeds the 20 MB upload limit.")
    if not contents.startswith(b"%PDF-"):
        raise HTTPException(status_code=415, detail="The uploaded file is not a valid PDF.")

    return await run_in_threadpool(
        _store_report, file.filename, contents, company_name, filing_type, fiscal_year
    )


@router.post(
    "/documents/from-url",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    tags=["documents"],
)
async def import_document_from_url(request: ImportReportRequest) -> DocumentResponse:
    """Fetch one direct public PDF URL and extract it like an uploaded report."""
    try:
        contents, filename = await fetch_report_pdf(request.url, document_store.max_upload_bytes)
    except ReportFetchError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return await run_in_threadpool(
        _store_report,
        filename,
        contents,
        request.company_name,
        request.filing_type,
        request.fiscal_year,
        request.url,
    )


def _store_report(
    filename: str,
    contents: bytes,
    company_name: str | None,
    filing_type: str | None,
    fiscal_year: str | None,
    source_url: str | None = None,
) -> DocumentResponse:
    """Use the same PDF validation and persistence path for both input methods."""
    try:
        pages = extract_pdf_pages(contents)
    except PdfReadError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    if not any(page.text.strip() for page in pages):
        raise HTTPException(
            status_code=422,
            detail="No selectable text was found. Scanned PDFs need OCR, which is not supported yet.",
        )

    document = document_store.add(
        filename,
        pages,
        company_name=company_name.strip() if company_name and company_name.strip() else None,
        filing_type=filing_type.strip() if filing_type and filing_type.strip() else None,
        fiscal_year=fiscal_year,
        pdf_contents=contents,
        source_url=source_url,
    )
    return DocumentResponse(
        document_id=document.document_id,
        filename=document.filename,
        page_count=len(document.pages),
        message="PDF text extracted and ready for research.",
        company_name=document.company_name,
        filing_type=document.filing_type,
        fiscal_year=document.fiscal_year,
        source_url=document.source_url,
        metadata_suggestions=suggest_report_metadata(pages),
        metadata_confirmed=document.metadata_confirmed,
    )


@router.get(
    "/documents/{document_id}/financial-tables",
    response_model=DocumentFinancialTablesResponse,
    tags=["documents"],
)
def get_document_financial_tables(document_id: str) -> DocumentFinancialTablesResponse:
    """Return supported year-column tables with raw values and source pages."""
    document = document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found. Upload it again.")
    tables = [
        ExtractedFinancialTable(
            scope=table.scope,
            page_number=table.page_number,
            years=list(table.years),
            unit_context=table.unit_context,
            rows=[
                ExtractedFinancialRow(
                    metric=row.label,
                    values_by_year=row.values_by_year,
                    percentages_by_year=row.percentages_by_year,
                    section=row.section,
                )
                for row in table.rows
            ],
        )
        for page in document.pages
        for table in page.year_tables
    ]
    return DocumentFinancialTablesResponse(
        document_id=document.document_id,
        filename=document.filename,
        tables=tables,
    )


@router.get(
    "/documents/{document_id}/financial-facts",
    response_model=DocumentFinancialFactsResponse,
    tags=["documents"],
)
def get_document_financial_facts(document_id: str) -> DocumentFinancialFactsResponse:
    """Return supported common metrics projected from the saved source tables."""
    document = document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found. Upload it again.")
    return DocumentFinancialFactsResponse(
        document_id=document.document_id,
        filename=document.filename,
        facts=extract_structured_financial_facts(document),
    )


@router.get("/documents/{document_id}/reconciliations", tags=["documents"])
def document_reconciliations(document_id: str) -> list[Reconciliation]:
    """Recompute supported statement identities with their source cells."""
    document = document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")
    return reconcile(document)


@router.patch(
    "/documents/{document_id}/metadata",
    response_model=DocumentResponse,
    tags=["documents"],
)
def update_document_metadata(
    document_id: str,
    request: UpdateDocumentMetadataRequest,
) -> DocumentResponse:
    """Save report labels after reviewing or correcting cover-page suggestions."""
    document = document_store.update_metadata(
        document_id,
        company_name=request.company_name,
        filing_type=request.filing_type,
        fiscal_year=request.fiscal_year,
    )
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found. Upload it again.")
    return DocumentResponse(
        document_id=document.document_id,
        filename=document.filename,
        page_count=len(document.pages),
        message="Report labels saved.",
        company_name=document.company_name,
        filing_type=document.filing_type,
        fiscal_year=document.fiscal_year,
        source_url=document.source_url,
        metadata_suggestions=suggest_report_metadata(document.pages),
        metadata_confirmed=document.metadata_confirmed,
    )


@router.post(
    "/documents/{document_id}/questions",
    response_model=ResearchAnswerResponse,
    tags=["questions"],
    summary="Ask a question about one report",
    description=(
        "Retrieves evidence from the selected saved report and returns an answer "
        "with one-based physical PDF page references. The application may abstain "
        "when the report does not support an answer."
    ),
    responses={
        404: {"model": ErrorResponse, "description": "The report ID is not in storage."},
        500: {
            "model": ErrorResponse,
            "description": "The configured answer provider is unsupported.",
        },
        502: {
            "model": ErrorResponse,
            "description": "Answer generation did not return a usable result.",
        },
        503: {
            "model": ErrorResponse,
            "description": "A required model, retrieval, or document-store service is unavailable.",
        },
    },
)
def ask_question(document_id: str, request: AnswerRequest) -> ResearchAnswerResponse:
    """Answer using configured report retrieval and physical page citations."""
    document = document_store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found. Upload it again.")
    return research_document(document, request.question)


@router.post(
    "/research",
    response_model=ResearchResponse,
    tags=["questions"],
)
def compare_reports(request: ResearchRequest) -> ResearchResponse:
    """Answer one question separately from each selected report."""
    documents = [document_store.get(document_id) for document_id in request.document_ids]
    if any(document is None for document in documents):
        raise HTTPException(
            status_code=404, detail="One or more documents were not found. Upload them again."
        )

    return research_reports(
        [document for document in documents if document is not None], request.question
    )


@router.post("/research/snapshots", tags=["questions"])
def create_snapshot(request: RunRequest) -> Snapshot:
    """Run research once and return a downloadable record with source hashes."""
    if len(set(request.document_ids)) != len(request.document_ids):
        raise HTTPException(status_code=422, detail="Choose distinct reports.")
    if request.mode == "agent" and len(request.document_ids) != 1:
        raise HTTPException(status_code=422, detail="Agent mode currently supports one report.")
    docs = []
    for key in request.document_ids:
        document = document_store.get(key)
        if document is None:
            raise HTTPException(status_code=404, detail="Report not found.")
        docs.append(document)
    return capture(document_store, docs, request.question, request.mode)


@router.post("/research/snapshots/reopen", tags=["questions"])
def reopen_snapshot(record: dict[str, object]) -> dict[str, object]:
    """Validate a saved record and check the available originals without inference."""
    try:
        snapshot = Snapshot.model_validate(record)
    except ValidationError as exc:
        raise HTTPException(
            status_code=422, detail="Invalid or unsupported research record."
        ) from exc
    verified = [
        d.document_id
        for d in snapshot.filings
        if d.sha256 and pdf_hash(document_store, d.document_id) == d.sha256
    ]
    return {"snapshot": snapshot, "verified_documents": verified, "replay": replay(snapshot)}


@router.post("/research/snapshots/stream", tags=["questions"])
async def stream_snapshot(request: RunRequest) -> StreamingResponse:
    """Stream phase starts followed by exactly one snapshot or safe error."""

    async def events() -> AsyncIterator[str]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[str | None] = asyncio.Queue()

        def send(stage: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, stage)

        async def run() -> Snapshot:
            token = listener.set(send)
            try:
                send("Opening selected reports")
                with collect_model_usage(), timed("research_execution"):
                    return await run_in_threadpool(create_snapshot, request)
            finally:
                listener.reset(token)
                queue.put_nowait(None)

        task = asyncio.create_task(run())
        try:
            while (stage := await queue.get()) is not None:
                yield json.dumps({"stage": stage}) + "\n"
            record = await task
            yield '{"record":' + record.model_dump_json() + "}\n"
        except HTTPException as error:
            yield json.dumps({"error": error.detail}) + "\n"
        except Exception:
            logging.getLogger(__name__).exception("Research stream failed")
            yield (
                json.dumps(
                    {"error": "Research failed. Check the report database and model service."}
                )
                + "\n"
            )
        finally:
            if not task.done():
                task.cancel()

    return StreamingResponse(
        events(), media_type="application/x-ndjson", headers={"X-Accel-Buffering": "no"}
    )
