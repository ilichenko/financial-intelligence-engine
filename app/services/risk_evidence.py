"""Locate and quote text from annual-report risk-factor sections."""

import re

from app.schemas.answers import SourceExcerpt
from app.services.document_store import Document


def risk_factor_pages(document: Document) -> set[int]:
    """Find physical pages inside the filing's Item 1A risk-factor section."""
    return {page_number for page_number, _text in risk_section_texts(document)}


def risk_section_texts(document: Document) -> list[tuple[int, str]]:
    """Return page text clipped to the Item 1A section's actual boundaries."""
    section_pages = []
    inside_section = False
    for page in document.pages:
        text = page.text
        if not inside_section:
            if "table of contents" in text[:1000].casefold():
                continue
            start = re.search(r"(?im)^\s*Item\s+1A\.?\s+Risk Factors\b", text)
            if start is None:
                continue
            text = text[start.end() :]
            inside_section = True

        end = re.search(r"(?im)^\s*Item\s+(?:1[BC]|2)\.", text)
        if end is not None:
            text = text[: end.start()]
        if text.strip():
            section_pages.append((page.page_number, text))
        if end is not None:
            break
    return section_pages


def risk_mentions(document: Document) -> list[tuple[int, str]]:
    """Return sentence-sized verbatim passages from the Item 1A pages."""
    mentions = []
    for page_number, text in risk_section_texts(document):
        for sentence in re.split(r"(?<=[.!?])\s+", text):
            quote = " ".join(sentence.split())
            if len(quote.split()) >= 8:
                mentions.append((page_number, quote))
    return mentions


def verbatim_risk_quotes(
    document: Document, question: str, sources: list[SourceExcerpt]
) -> list[SourceExcerpt]:
    """Return exact, topic-matched risk sentences when model verification fails."""
    ignored = {
        "what",
        "which",
        "does",
        "do",
        "did",
        "the",
        "and",
        "or",
        "to",
        "in",
        "on",
        "of",
        "for",
        "a",
        "an",
        "is",
        "are",
        "report",
        "company",
        "identify",
        "identifies",
        "identified",
        "mention",
        "mentions",
        "describe",
        "describes",
        "risk",
        "risks",
        "factor",
        "factors",
        "uncertainty",
        "uncertainties",
    }
    topics = [
        token
        for token in dict.fromkeys(re.findall(r"[a-z0-9]+", question.casefold()))
        if token not in ignored and (document.company_name or "").casefold() != token
    ]
    risk_signal = re.compile(
        r"\b(?:risk|risks|uncertaint\w*|expos\w*|shortage\w*|constraint\w*|"
        r"disruption\w*|fail\w*|unable|adversely|harm|loss\w*|limited|could|may)\b",
        re.IGNORECASE,
    )
    page_text = {
        page.page_number: " ".join(re.findall(r"[a-z0-9]+", page.text.casefold()))
        for page in document.pages
    }
    risk_pages = risk_factor_pages(document)
    candidates: list[tuple[int, int, SourceExcerpt, set[str]]] = []
    seen = set()
    pages = {page.page_number: page.text for page in document.pages}
    for source_rank, source in enumerate(sources):
        if risk_pages and source.page_number not in risk_pages:
            continue
        excerpt = pages.get(source.page_number, source.excerpt)
        for sentence_rank, sentence in enumerate(re.split(r"(?<=[.!?])\s+", excerpt)):
            sentence = sentence.strip()
            if (
                sentence.startswith("…")
                or sentence.endswith("…")
                or not risk_signal.search(sentence)
            ):
                continue
            normalized = " ".join(re.findall(r"[a-z0-9]+", sentence.casefold()))
            if (
                len(normalized.split()) < 10
                or normalized in seen
                or normalized not in page_text.get(source.page_number, "")
            ):
                continue
            matched_topics = {
                topic for topic in topics if re.search(rf"\b{re.escape(topic)}\w*\b", normalized)
            }
            if matched_topics:
                candidates.append((source_rank, sentence_rank, source, matched_topics))
                seen.add(normalized)

    quotes: list[SourceExcerpt] = []
    covered_topics: set[str] = set()
    while candidates and len(quotes) < 2:
        best = max(
            (item for item in candidates if item[3] - covered_topics),
            key=lambda item: (len(item[3] - covered_topics), -item[0], -item[1]),
            default=None,
        )
        if best is None:
            break
        source = best[2]
        sentence = re.split(r"(?<=[.!?])\s+", pages[source.page_number])[best[1]]
        quotes.append(source.model_copy(update={"excerpt": sentence.strip()}))
        covered_topics.update(best[3])
        candidates.remove(best)
    return quotes
