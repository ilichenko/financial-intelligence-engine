import asyncio

import pytest

from app.services import sec_filings
from app.services.sec_filings import FilingSearchError


def test_search_returns_recent_annual_filing_urls(monkeypatch) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "FIE test developer@sample.org")

    async def fake_get_json(_client, url):
        if url == sec_filings.SEC_TICKERS_URL:
            return {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
        return {
            "name": "Apple Inc.",
            "filings": {
                "recent": {
                    "form": ["8-K", "10-K"],
                    "accessionNumber": ["0000320193-25-000001", "0000320193-25-000002"],
                    "primaryDocument": ["current.htm", "annual.htm"],
                    "filingDate": ["2025-07-30", "2025-10-31"],
                    "reportDate": ["2025-06-30", "2025-09-27"],
                }
            },
        }

    monkeypatch.setattr(sec_filings, "_get_json", fake_get_json)
    filings = asyncio.run(sec_filings.search_annual_filings("AAPL"))

    assert len(filings) == 1
    assert filings[0]["form"] == "10-K"
    assert filings[0]["fiscal_year"] == "2025"
    assert filings[0]["document_url"].endswith("/annual.htm")
    assert filings[0]["filing_url"].endswith("0000320193-25-000002-index.html")


def test_search_requires_sec_contact(monkeypatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    with pytest.raises(FilingSearchError, match="SEC_USER_AGENT"):
        asyncio.run(sec_filings.search_annual_filings("AAPL"))


def test_search_rejects_placeholder_contact(monkeypatch) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "FIE developer@example.com")
    with pytest.raises(FilingSearchError, match="SEC_USER_AGENT"):
        asyncio.run(sec_filings.search_annual_filings("AAPL"))


def test_company_name_search_prefers_the_shortest_name_prefix(monkeypatch) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "FIE test developer@sample.org")
    submissions_requested = []

    async def fake_get_json(_client, url):
        if url == sec_filings.SEC_TICKERS_URL:
            return {
                "0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."},
                "1": {
                    "cik_str": 1487712,
                    "ticker": "APLE",
                    "title": "Apple Hospitality REIT, Inc.",
                },
            }
        submissions_requested.append(url)
        return {"name": "Apple Inc.", "filings": {"recent": {}}}

    monkeypatch.setattr(sec_filings, "_get_json", fake_get_json)
    asyncio.run(sec_filings.search_annual_filings("Apple"))

    assert submissions_requested[0].endswith("CIK0000320193.json")


def test_search_skips_incomplete_filing_rows(monkeypatch) -> None:
    monkeypatch.setenv("SEC_USER_AGENT", "FIE test developer@sample.org")

    async def fake_get_json(_client, url):
        if url == sec_filings.SEC_TICKERS_URL:
            return {"0": {"cik_str": 320193, "ticker": "AAPL", "title": "Apple Inc."}}
        return {
            "name": "Apple Inc.",
            "filings": {
                "recent": {
                    "form": ["10-K"],
                    "accessionNumber": [],
                    "primaryDocument": ["annual.htm"],
                    "filingDate": ["2025-10-31"],
                }
            },
        }

    monkeypatch.setattr(sec_filings, "_get_json", fake_get_json)

    assert asyncio.run(sec_filings.search_annual_filings("AAPL")) == []


def test_filings_search_rejects_short_or_oversized_queries() -> None:
    with pytest.raises(FilingSearchError):
        asyncio.run(sec_filings.search_annual_filings("A"))
