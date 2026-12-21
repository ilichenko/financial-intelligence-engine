"""Suggest report labels from the PDF cover pages without replacing user review."""

from __future__ import annotations

import re

from app.schemas.answers import MetadataSuggestion, ReportMetadataSuggestions
from app.services.pdf_reader import PageText

FORM_RE = re.compile(r"\bFORM\s+(10\s*[-–]?\s*[KQ]|20\s*[-–]?\s*F|40\s*[-–]?\s*F)\b", re.I)
FISCAL_YEAR_END_RE = re.compile(
    r"\b(?:fiscal\s+year|year)\s+ended\b.{0,100}?\b((?:19|20)\d{2})\b",
    re.I,
)
LEGAL_SUFFIX_RE = re.compile(
    r"\b(?:incorporated|inc\.?|corporation|corp\.?|companies|company|"
    r"limited|ltd\.?|plc|llc|l\.p\.)\s*$",
    re.I,
)
SPLIT_NAME_RE = re.compile(r"\b[A-Za-z]{2}(?:\s+[A-Za-z]){2,}\b")
TITLE_YEAR_RE = re.compile(r"\b(?:(?:fiscal|fy)\s+)?((?:19|20)\d{2})\s+annual\s+report\b", re.I)


def _clean(text: str) -> str:
    for ligature, replacement in (("ﬁ", "fi"), ("ﬂ", "fl"), ("ﬃ", "ffi"), ("ﬄ", "ffl")):
        text = text.replace(ligature, replacement)
    text = re.sub(r"\bY\s+ear\b", "Year", text, flags=re.I)
    text = SPLIT_NAME_RE.sub(lambda match: re.sub(r"\s+", "", match.group()), text)
    return " ".join(text.split()).strip(" |\t")


def _company_suggestion(pages: list[PageText]) -> MetadataSuggestion | None:
    lines = [
        (page.page_number, _clean(line))
        for page in pages[:4]
        for line in page.text.splitlines()
        if line.strip()
    ]
    exact_name = re.compile(r"exact\s+name\s+of\s+(?:the\s+)?registrant", re.I)
    for index, (page_number, line) in enumerate(lines):
        if exact_name.search(line):
            prefix = exact_name.split(line, maxsplit=1)[0].strip(" (:-")
            candidate = prefix if len(prefix) >= 3 else (lines[index - 1][1] if index else "")
            if candidate and len(candidate) <= 100:
                return MetadataSuggestion(value=candidate, page_number=page_number)
    # Prefer the report title area to incidental prose ending in a legal word
    # such as "company". Annual reports often put the year/title and issuer
    # name on separate cover lines (Target is one example).
    for index, (page_number, line) in enumerate(lines):
        match = re.search(
            r"^(.{2,80}?)\s+(?:(?:fiscal|fy)\s+)?(?:19|20)\d{2}\s+annual\s+report\b",
            line,
            re.I,
        )
        if not match:
            match = re.search(
                r"^(.{2,80}?)\s+annual\s+report\s+(?:19|20)\d{2}\b",
                line,
                re.I,
            )
        if match:
            candidate = match.group(1).strip(" :—–-")
            if not candidate:
                candidate = " ".join(
                    next_line
                    for _, next_line in lines[index + 1 : index + 3]
                    if not re.search(r"\bannual\s+report\b", next_line, re.I)
                )
            candidate = candidate.strip(" :—–-")
            if candidate and len(candidate.split()) <= 8:
                return MetadataSuggestion(value=candidate, page_number=page_number)
    for index, (page_number, line) in enumerate(lines[:80]):
        candidates = [line]
        if index:
            candidates.append(f"{lines[index - 1][1]} {line}")
        for candidate in candidates:
            candidate = re.sub(r"\(.*$", "", candidate).strip(" :—–-")
            if (
                LEGAL_SUFFIX_RE.search(candidate)
                and len(candidate.split()) >= 2
                and len(candidate) <= 100
            ):
                return MetadataSuggestion(value=candidate, page_number=page_number)
    return None


def suggest_report_metadata(pages: list[PageText]) -> ReportMetadataSuggestions:
    """Return conservative cover-page guesses, with pages for human confirmation."""
    cover_pages = pages[:4]
    company = _company_suggestion(cover_pages)
    filing = None
    fiscal_year = None
    for page in cover_pages:
        text = _clean(page.text)
        form = FORM_RE.search(text)
        if form:
            filing_type = (
                re.sub(r"\s+", "", form.group(1).upper())
                .replace("10K", "10-K")
                .replace("10Q", "10-Q")
                .replace("20F", "20-F")
                .replace("40F", "40-F")
            )
            filing = MetadataSuggestion(value=filing_type, page_number=page.page_number)
            break
        if filing is None and re.search(r"\bannual\s+report\b", text, re.I):
            filing = MetadataSuggestion(value="Annual report", page_number=page.page_number)
    for page in cover_pages:
        text = _clean(page.text)
        end = FISCAL_YEAR_END_RE.search(text)
        title = TITLE_YEAR_RE.search(text)
        if end:
            fiscal_year = MetadataSuggestion(value=end.group(1), page_number=page.page_number)
            break
        if fiscal_year is None and title:
            fiscal_year = MetadataSuggestion(value=title.group(1), page_number=page.page_number)
    return ReportMetadataSuggestions(
        company_name=company,
        filing_type=filing,
        fiscal_year=fiscal_year,
    )
