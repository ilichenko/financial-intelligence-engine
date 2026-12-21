import asyncio
from collections.abc import AsyncIterator

import httpx
import pytest

from app.services import report_fetcher
from app.services.report_fetcher import ReportFetchError


class FakeResponse:
    def __init__(
        self,
        chunks: list[bytes],
        *,
        status_code: int = 200,
        headers: dict[str, str] | None = None,
    ) -> None:
        self.chunks = chunks
        self.status_code = status_code
        self.headers = headers or {}
        self.request = httpx.Request("GET", "https://example.com/report.pdf")

    async def __aenter__(self) -> "FakeResponse":
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            response = httpx.Response(self.status_code, request=self.request)
            raise httpx.HTTPStatusError("bad status", request=self.request, response=response)

    async def aiter_bytes(self) -> AsyncIterator[bytes]:
        for chunk in self.chunks:
            yield chunk


class FakeClient:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response

    async def __aenter__(self) -> "FakeClient":
        return self

    async def __aexit__(self, *_args: object) -> None:
        return None

    def stream(self, _method: str, _url: str) -> FakeResponse:
        return self.response


def _resolve_to_public_ip(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        report_fetcher.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(2, 1, 6, "", ("8.8.8.8", 443))],
    )


def _use_response(
    monkeypatch: pytest.MonkeyPatch,
    response: FakeResponse,
) -> None:
    _resolve_to_public_ip(monkeypatch)
    monkeypatch.setattr(
        report_fetcher.httpx,
        "AsyncClient",
        lambda **_kwargs: FakeClient(response),
    )


@pytest.mark.parametrize(
    "url",
    [
        "http://example.com/report.pdf",
        "https://user:pass@example.com/report.pdf",
        "https://example.com:8443/report.pdf",
        "https://example.com:invalid/report.pdf",
    ],
)
def test_fetch_rejects_urls_outside_https_policy(url: str) -> None:
    with pytest.raises(ReportFetchError):
        report_fetcher._validate_public_host(url)


def test_fetch_rejects_private_dns_results(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        report_fetcher.socket,
        "getaddrinfo",
        lambda *_args, **_kwargs: [(2, 1, 6, "", ("127.0.0.1", 443))],
    )

    with pytest.raises(ReportFetchError, match="public internet host"):
        report_fetcher._validate_public_host("https://example.com/report.pdf")


def test_fetch_maps_dns_failures_to_a_user_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_lookup(*_args: object, **_kwargs: object) -> None:
        raise OSError("DNS unavailable")

    monkeypatch.setattr(report_fetcher.socket, "getaddrinfo", fail_lookup)

    with pytest.raises(ReportFetchError, match="host could not be reached"):
        report_fetcher._validate_public_host("https://example.com/report.pdf")


def test_fetch_accepts_a_bounded_pdf_and_decodes_its_filename(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_response(monkeypatch, FakeResponse([b"%PDF-1.7", b" content"]))

    contents, filename = asyncio.run(
        report_fetcher.fetch_report_pdf("https://example.com/annual%20report.PDF", 100)
    )

    assert contents == b"%PDF-1.7 content"
    assert filename == "annual report.PDF"


@pytest.mark.parametrize(
    ("response", "maximum", "message"),
    [
        (FakeResponse([], status_code=302), 100, "redirects"),
        (FakeResponse([], headers={"content-length": "101"}), 100, "20 MB"),
        (FakeResponse([b"%PDF-1.7", b"too large"]), 8, "20 MB"),
        (FakeResponse([b"not a PDF"]), 100, "valid PDF"),
    ],
)
def test_fetch_rejects_redirects_oversized_and_non_pdf_responses(
    monkeypatch: pytest.MonkeyPatch,
    response: FakeResponse,
    maximum: int,
    message: str,
) -> None:
    _use_response(monkeypatch, response)

    with pytest.raises(ReportFetchError, match=message):
        asyncio.run(report_fetcher.fetch_report_pdf("https://example.com/report", maximum))


def test_fetch_translates_http_status_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    _use_response(monkeypatch, FakeResponse([], status_code=503))

    with pytest.raises(ReportFetchError, match="HTTP 503"):
        asyncio.run(report_fetcher.fetch_report_pdf("https://example.com/report.pdf", 100))


def test_fetch_uses_a_fallback_filename_without_a_pdf_suffix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _use_response(monkeypatch, FakeResponse([b"%PDF-1.7"]))

    _, filename = asyncio.run(
        report_fetcher.fetch_report_pdf("https://example.com/annual-report", 100)
    )

    assert filename == "financial-report.pdf"
