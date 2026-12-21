"""Find recent annual filings through the SEC's public submissions API."""

from __future__ import annotations

import os
import re

import httpx
from pydantic import TypeAdapter

SEC_TICKERS_URL = "https://www.sec.gov/files/company_tickers.json"
SEC_SUBMISSIONS_URL = "https://data.sec.gov/submissions/CIK{cik}.json"
ANNUAL_FORMS = {"10-K", "10-K/A", "20-F", "20-F/A", "40-F", "40-F/A"}
_JSON_OBJECT_ADAPTER: TypeAdapter[dict[str, object]] = TypeAdapter(dict[str, object])


class FilingSearchError(ValueError):
    """The SEC filing search could not be completed safely."""


async def _get_json(client: httpx.AsyncClient, url: str) -> dict[str, object]:
    response = await client.get(url)
    response.raise_for_status()
    payload: object = response.json()
    return _JSON_OBJECT_ADAPTER.validate_python(payload)


def _string_list(payload: dict[str, object], key: str) -> list[str] | None:
    value = payload.get(key)
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        return None
    return [item for item in value if isinstance(item, str)]


def _nullable_string_list(payload: dict[str, object], key: str) -> list[str | None] | None:
    value = payload.get(key)
    if not isinstance(value, list) or any(
        item is not None and not isinstance(item, str) for item in value
    ):
        return None
    return [item if isinstance(item, str) else None for item in value]


def _filing_urls(cik: str, accession: str, primary_document: str) -> tuple[str, str]:
    if not re.fullmatch(r"\d{10}-\d{2}-\d{6}", accession):
        raise ValueError("Invalid SEC accession number.")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", primary_document) or ".." in primary_document:
        raise ValueError("Invalid SEC filing document name.")
    folder = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{accession.replace('-', '')}"
    return f"{folder}/{accession}-index.html", f"{folder}/{primary_document}"


def _matching_companies(companies: dict[str, object], query: str) -> list[dict[str, object]]:
    normalized_query = " ".join(re.findall(r"[a-z0-9]+", query))
    candidates: list[tuple[int, int, str, dict[str, object]]] = []
    for value in companies.values():
        if not isinstance(value, dict):
            continue
        name = value.get("title")
        ticker = value.get("ticker")
        if not isinstance(name, str):
            continue
        ticker = ticker if isinstance(ticker, str) else ""
        normalized_name = " ".join(re.findall(r"[a-z0-9]+", name.casefold()))
        rank = _company_match_rank(query, normalized_query, ticker, normalized_name)
        if rank is not None:
            candidates.append((rank, len(normalized_name), name.casefold(), value))

    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
    if not candidates:
        return []
    best_rank = candidates[0][0]
    return [company for rank, _, _, company in candidates if rank == best_rank][:3]


def _company_match_rank(
    query: str, normalized_query: str, ticker: str, normalized_name: str
) -> int | None:
    if query == ticker.casefold() or query == normalized_name:
        return 0
    if ticker.casefold().startswith(query) or normalized_name.startswith(normalized_query):
        return 1
    if query in ticker.casefold() or normalized_query in normalized_name:
        return 2
    return None


async def _annual_filings_for_company(
    client: httpx.AsyncClient, company: dict[str, object]
) -> list[dict[str, str | None]]:
    cik_value = company.get("cik_str")
    if not isinstance(cik_value, (str, int)):
        return []
    cik = str(cik_value).zfill(10)
    submissions = await _get_json(client, SEC_SUBMISSIONS_URL.format(cik=cik))
    filings = submissions.get("filings")
    recent = filings.get("recent") if isinstance(filings, dict) else None
    if not isinstance(recent, dict):
        return []

    forms = _string_list(recent, "form")
    accessions = _string_list(recent, "accessionNumber")
    primary_documents = _string_list(recent, "primaryDocument")
    filing_dates = _string_list(recent, "filingDate")
    report_dates = _nullable_string_list(recent, "reportDate")
    if forms is None or accessions is None or primary_documents is None or filing_dates is None:
        return []

    usable_count = min(len(forms), len(accessions), len(primary_documents), len(filing_dates))
    company_name = submissions.get("name") or company.get("title") or ""
    results = []
    for index, form in enumerate(forms[:usable_count]):
        if form not in ANNUAL_FORMS:
            continue
        filing_url, document_url = _filing_urls(cik, accessions[index], primary_documents[index])
        filed = filing_dates[index]
        report_date = (
            report_dates[index] if report_dates is not None and index < len(report_dates) else None
        )
        results.append(
            {
                "company_name": str(company_name),
                "form": form,
                "fiscal_year": (report_date or filed)[:4] if report_date or filed else None,
                "filing_date": filed,
                "filing_url": filing_url,
                "document_url": document_url,
            }
        )
    return results


async def search_annual_filings(query: str, limit: int = 8) -> list[dict[str, str | None]]:
    """Return recent annual SEC filings; users open them and save a PDF for upload."""
    query = " ".join(query.split()).casefold()
    if len(query) < 2 or len(query) > 100:
        raise FilingSearchError(
            "Enter at least two characters to search SEC company names or tickers."
        )
    user_agent = os.getenv("SEC_USER_AGENT", "").strip()
    if (
        len(user_agent) < 12
        or "@" not in user_agent
        or any(
            placeholder in user_agent.casefold()
            for placeholder in ("example.com", "your-domain", "replace-me")
        )
    ):
        raise FilingSearchError(
            "Set SEC_USER_AGENT in .env to a descriptive app name and contact email before searching SEC EDGAR."
        )

    try:
        async with httpx.AsyncClient(
            follow_redirects=False,
            timeout=httpx.Timeout(12.0, connect=5.0),
            trust_env=False,
            headers={"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"},
        ) as client:
            companies = await _get_json(client, SEC_TICKERS_URL)
            results: list[dict[str, str | None]] = []
            for company in _matching_companies(companies, query):
                results.extend(await _annual_filings_for_company(client, company))
                if len(results) >= limit:
                    return results[:limit]
            return results
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise FilingSearchError(
            "SEC EDGAR could not return filing data right now. Try again later."
        ) from exc
