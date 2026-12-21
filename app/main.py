"""FastAPI application entry point."""

import os
from pathlib import Path

from fastapi import Depends, FastAPI, Request, Response
from fastapi.openapi.docs import get_redoc_html, get_swagger_ui_html
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.base import RequestResponseEndpoint

from app.api.routes import router
from app.security import require_auth
from app.services.answer_generator import (
    AnswerGenerationError,
    MissingApiKeyError,
    ProviderUnavailableError,
    UnsupportedProviderError,
)
from app.services.document_store import DocumentStoreUnavailableError
from app.services.question_answering import RetrievalProviderError

app = FastAPI(
    title="Financial Intelligence Engine",
    description=(
        "Upload financial report PDFs and ask evidence-based questions about one report "
        "or compare evidence across reports."
    ),
    version="0.1.0",
    openapi_url=None,
    docs_url=None,
    redoc_url=None,
    dependencies=[Depends(require_auth)],
)


@app.middleware("http")
async def local_security_headers(request: Request, call_next: RequestResponseEndpoint) -> Response:
    """Prevent caching and limit the origins used by the local workspace."""
    response = await call_next(request)
    response.headers["Cache-Control"] = "no-store"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; script-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; "
        "style-src 'self' 'unsafe-inline' https://cdn.jsdelivr.net; font-src 'self' https://cdn.jsdelivr.net; img-src 'self' data:; "
        "connect-src 'self'; object-src 'none'; base-uri 'self'; frame-ancestors 'none'"
    )
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    return response


app.include_router(router)


@app.exception_handler(RetrievalProviderError)
@app.exception_handler(MissingApiKeyError)
@app.exception_handler(ProviderUnavailableError)
@app.exception_handler(DocumentStoreUnavailableError)
async def service_unavailable_handler(_request: Request, exc: Exception) -> JSONResponse:
    """Report unavailable storage or model services as temporary failures."""
    return JSONResponse(
        status_code=503,
        content={"detail": str(exc)},
    )


@app.exception_handler(AnswerGenerationError)
async def generation_failed(_request: Request, exc: AnswerGenerationError) -> JSONResponse:
    """Map an invalid upstream model response to a gateway error."""
    return JSONResponse(status_code=502, content={"detail": str(exc)})


@app.exception_handler(UnsupportedProviderError)
async def unsupported_provider(_request: Request, exc: UnsupportedProviderError) -> JSONResponse:
    """Report a server-side provider configuration error."""
    return JSONResponse(status_code=500, content={"detail": str(exc)})


app.mount(
    "/static",
    StaticFiles(directory=Path(__file__).parent / "static"),
    name="static",
)


@app.get("/", include_in_schema=False)
def browser_interface() -> FileResponse:
    """Serve the report research workspace."""
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/workspace-settings", include_in_schema=False)
def workspace_settings() -> dict[str, str]:
    """Expose only allowlisted configuration labels, never credentials or service URLs."""
    provider = os.getenv("AI_PROVIDER", "extractive").strip().lower()
    retrieval = os.getenv("RETRIEVAL_PROVIDER", "bm25").strip().lower()
    return {
        "answers": {
            "extractive": "Extractive search",
            "local": "Local model",
            "openai": "OpenAI",
        }.get(provider, "Unknown provider"),
        "retrieval": {
            "bm25": "BM25 keyword search",
            "vector": "Vector search",
            "hybrid": "Hybrid search (BM25 + vectors)",
        }.get(retrieval, "Unknown retrieval"),
    }


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """Return a small status response for local development."""
    return {"status": "ok"}


@app.get("/openapi.json", include_in_schema=False)
def openapi_schema() -> dict[str, object]:
    """Serve the API schema through the authenticated route dependency."""
    return app.openapi()


@app.get("/docs", include_in_schema=False, response_class=HTMLResponse)
def swagger_docs() -> HTMLResponse:
    """Serve the authenticated interactive API explorer."""
    return get_swagger_ui_html(openapi_url="/openapi.json", title=f"{app.title} - Swagger UI")


@app.get("/redoc", include_in_schema=False, response_class=HTMLResponse)
def redoc_docs() -> HTMLResponse:
    """Serve the authenticated API reference."""
    return get_redoc_html(openapi_url="/openapi.json", title=f"{app.title} - ReDoc")
