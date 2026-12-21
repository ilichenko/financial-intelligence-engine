"""Fetch one direct HTTPS PDF URL for the local research prototype."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import unquote, urlsplit

import httpx


class ReportFetchError(ValueError):
    """A report URL could not be fetched as a safe, bounded PDF."""


def _validate_public_host(url: str) -> None:
    parsed = urlsplit(url)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise ReportFetchError("Enter a public HTTPS link directly to a PDF report.")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ReportFetchError("Only standard HTTPS links are supported.") from exc
    if port not in (None, 443):
        raise ReportFetchError("Only standard HTTPS links are supported.")
    try:
        addresses = set()
        for result in socket.getaddrinfo(parsed.hostname, 443, type=socket.SOCK_STREAM):
            address = result[4][0]
            if isinstance(address, str):
                addresses.add(address.split("%", 1)[0])
    except OSError as exc:
        raise ReportFetchError("The report host could not be reached.") from exc
    if not addresses or any(not ipaddress.ip_address(address).is_global for address in addresses):
        raise ReportFetchError("The link must resolve to a public internet host.")
    # shortcut: DNS is checked before connecting but not IP-pinned; keep this local-only until outbound egress is isolated.


async def fetch_report_pdf(url: str, max_bytes: int) -> tuple[bytes, str]:
    """Fetch a direct PDF without redirects, private hosts, or unbounded reads."""
    _validate_public_host(url)
    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(20.0, connect=8.0),
            trust_env=False,
            headers={"User-Agent": "FinancialIntelligenceEngine/0.1 local research prototype"},
        ) as client:
            async with client.stream("GET", url) as response:
                if 300 <= response.status_code < 400:
                    raise ReportFetchError("This link redirects. Use the final PDF link instead.")
                response.raise_for_status()
                length = response.headers.get("content-length")
                if length and length.isdigit() and int(length) > max_bytes:
                    raise ReportFetchError("PDF exceeds the 20 MB import limit.")
                chunks = []
                size = 0
                async for chunk in response.aiter_bytes():
                    size += len(chunk)
                    if size > max_bytes:
                        raise ReportFetchError("PDF exceeds the 20 MB import limit.")
                    chunks.append(chunk)
                contents = b"".join(chunks)
                if not contents.startswith(b"%PDF-"):
                    raise ReportFetchError("The link did not return a valid PDF file.")
    except httpx.HTTPStatusError as exc:
        raise ReportFetchError(
            f"The report host returned HTTP {exc.response.status_code}."
        ) from exc
    except httpx.RequestError as exc:
        raise ReportFetchError("The report PDF could not be downloaded.") from exc

    filename = unquote(urlsplit(url).path.rsplit("/", 1)[-1])
    if not filename.lower().endswith(".pdf"):
        filename = "financial-report.pdf"
    return contents, filename
