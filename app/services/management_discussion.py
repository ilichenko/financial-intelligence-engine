"""Locate the Item 7 MD&A section in a text-based annual report."""

import re

from app.schemas.answers import AnswerResponse, SourceExcerpt
from app.services.document_store import Document


def management_discussion_pages(document: Document) -> set[int]:
    """Return pages in Item 7, excluding the table of contents and Item 7A/8."""
    pages = set()
    inside_section = False
    for page in document.pages:
        text = page.text
        if not inside_section:
            if "table of contents" in text[:1000].casefold():
                continue
            start = re.search(
                r"(?im)^\s*Item\s+7\.?\s+Management[’']s\s+Discussion\s+and\s+Analysis\b",
                text,
            )
            if start is None:
                continue
            text = text[start.end() :]
            inside_section = True

        end = re.search(r"(?im)^\s*Item\s+(?:7A|8)\.", text)
        if end is not None:
            break
        if text.strip():
            pages.add(page.page_number)
    return pages


def driver_failure_reason(evidence: AnswerResponse) -> str:
    """Explain why a retrieved driver answer was withheld."""
    method = evidence.method.casefold()
    if "no matching passages were found" in method:
        return "No relevant passages were retrieved for the driver question."
    if "claim verification failed" in method:
        return "The model's explanation failed the exact-quote check."
    if "numeric verification failed" in method:
        return "The model's numeric claims failed verification."
    if "answer scope verification failed" in method:
        return "The model's draft went beyond the supplied evidence."
    if "model abstained" in method:
        return "The model abstained because the retrieved passages did not establish an explicit reason."
    if "no valid retrieved-page citation" in method:
        return "The model did not provide a valid citation to a retrieved page."
    if evidence.sources:
        return "Passages were retrieved, but they did not support a verified explanation."
    return "No driver evidence was retrieved."


def direct_driver_quotes(document: Document, sources: list[SourceExcerpt]) -> list[SourceExcerpt]:
    """Keep exact report sentences that state a cause for a realized change."""
    cause = re.compile(
        r"\b(?:primarily due to|mainly due to|due to|driven by|attributable to|"
        r"because of|partially offset by|resulted from)\b",
        re.IGNORECASE,
    )
    change = re.compile(
        r"\b(?:increased|decreased|rose|fell|declined|improved|grew|growth|"
        r"higher|lower|change[d]?)\b",
        re.IGNORECASE,
    )
    topic = re.compile(
        r"\b(?:gross margin|costs?|expenses?|revenue|sales|operating income|net income)\b",
        re.IGNORECASE,
    )
    hypothetical = re.compile(
        r"\b(?:could|would|may|might|can)\b|subject to volatility|risk factors",
        re.IGNORECASE,
    )
    quotes: list[SourceExcerpt] = []
    seen = set()
    page_text = {page.page_number: page.text for page in document.pages}
    for source in sources:
        text = page_text.get(source.page_number, source.excerpt)
        pending: list[str] = []
        chunks = []
        for line in text.splitlines() or [text]:
            line = " ".join(line.split())
            if not line:
                continue
            words = re.findall(r"[A-Za-z]+", line)
            is_heading = words and all(
                word[0].isupper() or word.casefold() in {"and", "of", "the", "for"}
                for word in words
            )
            if len(words) <= 5 and is_heading and not line.endswith((".", ":")):
                pending.clear()
                continue
            pending.append(line)
            if line.endswith((".", "!", "?")):
                chunks.append(" ".join(pending))
                pending.clear()
            elif line.endswith(":") or sum(map(len, pending)) > 700:
                pending.clear()
        for chunk in chunks:
            for sentence in re.split(r"(?<=[.!?])\s+", chunk):
                sentence = sentence.strip()
                key = sentence.casefold()
                if (
                    len(sentence) < 40
                    or key in seen
                    or not cause.search(sentence)
                    or not change.search(sentence)
                    or not topic.search(sentence)
                    or hypothetical.search(sentence)
                ):
                    continue
                seen.add(key)
                quotes.append(
                    SourceExcerpt(
                        page_number=source.page_number,
                        excerpt=sentence,
                        document_id=document.document_id,
                        filename=document.filename,
                    )
                )
                if len(quotes) == 4:
                    return quotes
    return quotes
