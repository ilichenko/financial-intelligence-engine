"""BM25 keyword retrieval that returns evidence instead of generated claims."""

import hashlib
import os
import re
from collections import Counter
from dataclasses import dataclass
from math import log, sqrt

import httpx

from app.schemas.answers import SourceExcerpt
from app.services.document_store import Document
from app.services.vector_store import (
    Chunk,
    EmbeddedChunk,
    VectorStoreUnavailableError,
    load_report_chunks,
    report_chunks_match,
    save_report_chunks,
    search_report_pages,
)

WORD_RE = re.compile(r"[a-zA-Z0-9]+")
STOP_WORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "can",
    "did",
    "do",
    "does",
    "for",
    "from",
    "had",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "of",
    "on",
    "or",
    "that",
    "the",
    "their",
    "there",
    "these",
    "this",
    "to",
    "was",
    "were",
    "what",
    "when",
    "which",
    "who",
    "why",
    "will",
    "with",
    "you",
    "your",
}
MAX_SOURCES = 15
MAX_EXCERPT_CHARS = 1200
MAX_EXCERPT_WINDOWS = 2
MAX_FULL_PAGE_CHARS = 6000
BM25_K1 = 1.5
BM25_B = 0.75
EMBEDDING_MODEL_DEFAULT = "nomic-embed-text"
EMBEDDING_CHUNK_CHARS = 1800
EMBEDDING_CHUNK_OVERLAP = 250
RRF_CONSTANT = 60
_PAGE_EMBEDDING_CACHE: dict[tuple[str, str, str], dict[int, list[list[float]]]] = {}


@dataclass(frozen=True)
class ScoredSource:
    """A retrieved page excerpt and its raw BM25 ranking score."""

    source: SourceExcerpt
    score: float


class RetrievalProviderError(RuntimeError):
    """Raised when a configured external retriever is unavailable or misconfigured."""


def _tokens(text: str) -> list[str]:
    """Return normalized, non-stopword tokens while preserving frequencies."""

    def normalize(token: str) -> str:
        # Annual reports frequently use a plural in a question and singular
        # wording in a table header (for example, "revenues" / "revenue").
        # Normalize common English plurals without adding a stemming package.
        if len(token) > 4 and token.endswith("ies"):
            return token[:-3] + "y"
        if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
            return token[:-1]
        return token

    return [
        normalize(token.lower())
        for token in WORD_RE.findall(text)
        if len(token) > 1 and token.lower() not in STOP_WORDS
    ]


def _retrieval_query_terms(question: str) -> list[str]:
    """Add a small lexical expansion for common report-table paraphrases."""
    terms = list(dict.fromkeys(_tokens(question)))
    if re.search(
        r"\b(?:how\s+many|number\s+of|count\s+of)\b.{0,50}\bstores?\b|\bstore\s+count\b",
        question,
        re.IGNORECASE,
    ):
        terms.extend(term for term in ("count", "total", "store") if term not in terms)
    return terms


def _bm25_score(
    query_terms: list[str],
    page_tokens: list[str],
    document_frequency: Counter[str],
    page_count: int,
    average_page_length: float,
) -> float:
    """Score one page using BM25 term frequency and term rarity."""
    term_frequency = Counter(page_tokens)
    page_length = len(page_tokens)
    length_normalizer = BM25_K1 * (1 - BM25_B + BM25_B * page_length / average_page_length)
    score = 0.0

    for term in query_terms:
        frequency = term_frequency[term]
        if not frequency:
            continue
        pages_with_term = document_frequency[term]
        inverse_document_frequency = log(
            1 + (page_count - pages_with_term + 0.5) / (pages_with_term + 0.5)
        )
        score += inverse_document_frequency * (
            frequency * (BM25_K1 + 1) / (frequency + length_normalizer)
        )

    return score


def _make_excerpt(text: str, query_terms: list[str]) -> str:
    cleaned = " ".join(text.split())
    if len(cleaned) <= MAX_FULL_PAGE_CHARS:
        return cleaned
    lower_text = cleaned.lower()
    window_starts: set[int] = set()
    for term in query_terms:
        search_from = 0
        while (position := lower_text.find(term, search_from)) >= 0:
            window_starts.add(max(0, position - 180))
            search_from = position + len(term)

    if not window_starts:
        return cleaned[:MAX_EXCERPT_CHARS]

    candidates = []
    for start in sorted(window_starts):
        end = min(len(cleaned), start + MAX_EXCERPT_CHARS)
        window = lower_text[start:end]
        covered_terms = {term for term in query_terms if term in window}
        repeated_term_bonus = sum(
            min(window.count(term) - 1, 2) for term in covered_terms if window.count(term) > 1
        )
        score = len(covered_terms) + 0.25 * repeated_term_bonus
        candidates.append((start, end, score))

    selected: list[tuple[int, int]] = []
    for _ in range(MAX_EXCERPT_WINDOWS):
        best = max(
            (
                candidate
                for candidate in candidates
                if all(
                    candidate[1] <= selected_start or candidate[0] >= selected_end
                    for selected_start, selected_end in selected
                )
            ),
            key=lambda candidate: (candidate[2], -candidate[0]),
            default=None,
        )
        if best is None or best[2] == 0:
            break
        selected.append((best[0], best[1]))

    if not selected:
        start, end, _ = max(
            candidates,
            key=lambda candidate: (candidate[2], -candidate[0]),
        )
        selected = [(start, end)]

    snippets = []
    for start, end in sorted(selected):
        snippet = cleaned[start:end]
        if start:
            snippet = "…" + snippet
        if end < len(cleaned):
            snippet += "…"
        snippets.append(snippet)
    return "\n[… separate passage …]\n".join(snippets)


def _embedding_chunks(document: Document) -> list[Chunk]:
    chunks: list[Chunk] = []
    stride = EMBEDDING_CHUNK_CHARS - EMBEDDING_CHUNK_OVERLAP
    for page in document.pages:
        text = " ".join(page.text.split())
        starts = range(0, max(len(text), 1), stride)
        chunk_index = 0
        for start in starts:
            chunk = text[start : start + EMBEDDING_CHUNK_CHARS]
            if chunk:
                chunks.append((page.page_number, chunk_index, chunk))
                chunk_index += 1
            if start + EMBEDDING_CHUNK_CHARS >= len(text):
                break
    return chunks


def _ollama_embed(texts: list[str], model: str) -> list[list[float]]:
    base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    vectors: list[list[float]] = []
    try:
        with httpx.Client(timeout=180.0) as client:
            for offset in range(0, len(texts), 64):
                response = client.post(
                    f"{base_url}/api/embed",
                    json={"model": model, "input": texts[offset : offset + 64]},
                )
                response.raise_for_status()
                payload = response.json()
                vectors.extend(payload["embeddings"])
    except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
        raise RetrievalProviderError(
            "Hybrid retrieval needs the configured Ollama server and embedding model. "
            f"Check {base_url} and install {model!r}."
        ) from exc
    if len(vectors) != len(texts) or any(not vector for vector in vectors):
        raise RetrievalProviderError("Ollama returned an incomplete embedding response.")
    return vectors


def _page_embeddings(document: Document, model: str) -> dict[int, list[list[float]]]:
    digest = hashlib.sha256(
        "\n".join(f"{page.page_number}:{page.text}" for page in document.pages).encode()
    ).hexdigest()
    cache_key = (document.document_id, model, digest)
    cached = _PAGE_EMBEDDING_CACHE.get(cache_key)
    if cached is not None:
        return cached

    chunks = _embedding_chunks(document)
    try:
        stored = load_report_chunks(document.document_id, model, chunks)
    except VectorStoreUnavailableError as exc:
        raise RetrievalProviderError(str(exc)) from exc
    if stored is not None:
        if len(_PAGE_EMBEDDING_CACHE) >= 8:
            _PAGE_EMBEDDING_CACHE.pop(next(iter(_PAGE_EMBEDDING_CACHE)))
        _PAGE_EMBEDDING_CACHE[cache_key] = stored
        return stored

    chunk_vectors = _ollama_embed(
        ["search_document: " + chunk for _page, _index, chunk in chunks], model
    )
    page_vectors: dict[int, list[list[float]]] = {}
    embedded_chunks: list[EmbeddedChunk] = []
    for (page_number, chunk_index, chunk), vector in zip(chunks, chunk_vectors):
        page_vectors.setdefault(page_number, []).append(vector)
        embedded_chunks.append((page_number, chunk_index, chunk, vector))

    try:
        save_report_chunks(document.document_id, model, embedded_chunks)
    except VectorStoreUnavailableError as exc:
        raise RetrievalProviderError(str(exc)) from exc

    if len(_PAGE_EMBEDDING_CACHE) >= 8:
        _PAGE_EMBEDDING_CACHE.pop(next(iter(_PAGE_EMBEDDING_CACHE)))
    _PAGE_EMBEDDING_CACHE[cache_key] = page_vectors
    return page_vectors


def _cosine_similarity(left: list[float], right: list[float]) -> float:
    if len(left) != len(right):
        return 0.0
    left_norm = sqrt(sum(value * value for value in left))
    right_norm = sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return sum(a * b for a, b in zip(left, right)) / (left_norm * right_norm)


def _semantic_page_scores(document: Document, question: str, model: str) -> list[tuple[int, float]]:
    """Rank report pages using PostgreSQL cosine search when available."""
    chunks = _embedding_chunks(document)
    try:
        persistent_chunks_match = report_chunks_match(document.document_id, model, chunks)
    except VectorStoreUnavailableError as exc:
        raise RetrievalProviderError(str(exc)) from exc
    page_vectors = (
        _page_embeddings(document, model) if persistent_chunks_match is not True else None
    )
    query_vector = _ollama_embed(["search_query: " + question], model)[0]
    try:
        stored_scores = search_report_pages(document.document_id, model, query_vector)
    except VectorStoreUnavailableError as exc:
        raise RetrievalProviderError(str(exc)) from exc
    if stored_scores is not None:
        return stored_scores

    if page_vectors is None:
        page_vectors = _page_embeddings(document, model)
    similarities = {
        page_number: max(_cosine_similarity(query_vector, vector) for vector in vectors)
        for page_number, vectors in page_vectors.items()
    }
    return sorted(similarities.items(), key=lambda item: (-item[1], item[0]))


def _priority_financial_table_pages(document: Document, question: str) -> list[int]:
    """Keep matching consolidated statement pages available beside semantic hits."""
    query = question.casefold()
    priority: list[int] = []
    income_terms = (
        "revenue",
        "revenues",
        "sales",
        "operating income",
        "operating expenses",
        "product and distribution costs",
        "earnings",
        "per share",
        "diluted",
        "other under",
        "line item",
    )
    cash_flow_terms = (
        "cash flow",
        "cash flows",
        "capital expenditure",
        "capital expenditures",
        "property, plant and equipment",
        "dividends paid",
        "investing activities",
        "operating activities",
    )
    geographic_country = re.search(
        r"\b(?:china|canada|japan|united kingdom|south korea|brazil|mexico|france|germany|australia)\b",
        query,
    )
    company_operated_share = (
        "company-operated" in query
        and "revenue" in query
        and any(term in query for term in ("share", "percent", "percentage", "%"))
    )
    for page in document.pages:
        text = page.text.casefold()
        if company_operated_share and re.search(
            r"revenue from company-operated stores accounted for\s+\d+(?:\.\d+)?%"
            r"\s+of total net revenues during fiscal",
            text,
        ):
            priority.append(page.page_number)
        elif not company_operated_share and (
            any(term in query for term in income_terms)
            and (
                "consolidated results of operations" in text[:700]
                or "consolidated statements of earnings" in text[:700]
            )
        ):
            priority.append(page.page_number)
        elif (
            any(term in query for term in cash_flow_terms)
            and "consolidated statements of cash flows" in text[:700]
        ):
            priority.append(page.page_number)
        elif (
            geographic_country
            and any(term in query for term in ("revenue", "revenues", "sales"))
            and "information by geographic area" in text
            and geographic_country.group(0) in text
        ):
            priority.append(page.page_number)
    return priority


def _retrieve_hybrid_scored_sources(
    document: Document,
    question: str,
    limit: int,
) -> list[ScoredSource]:
    bm25_ranked = _retrieve_bm25_scored_sources(
        document, question, limit=max(len(document.pages), 1)
    )
    model = os.getenv("LOCAL_EMBEDDING_MODEL", EMBEDDING_MODEL_DEFAULT)
    semantic_ranked = _semantic_page_scores(document, question, model)
    bm25_ranks = {item.source.page_number: rank for rank, item in enumerate(bm25_ranked, start=1)}
    semantic_ranks = {
        page_number: rank for rank, (page_number, _) in enumerate(semantic_ranked, start=1)
    }
    page_text = {page.page_number: page.text for page in document.pages}
    query_terms = _retrieval_query_terms(question)
    fused = []
    for page in document.pages:
        score = (
            1 / (RRF_CONSTANT + bm25_ranks[page.page_number])
            if page.page_number in bm25_ranks
            else 0.0
        ) + (
            1 / (RRF_CONSTANT + semantic_ranks[page.page_number])
            if page.page_number in semantic_ranks
            else 0.0
        )
        if score > 0:
            fused.append((score, page.page_number))
    fused.sort(key=lambda item: (-item[0], item[1]))
    page_scores = {page_number: score for score, page_number in fused}
    page_by_number = {page.page_number: page for page in document.pages}
    priority_pages = _priority_financial_table_pages(document, question)
    ordered_pages = priority_pages + [
        page_number for _, page_number in fused if page_number not in priority_pages
    ]
    return [
        ScoredSource(
            source=SourceExcerpt(
                page_number=page_number,
                excerpt=_make_excerpt(page_text[page_number], query_terms),
            ),
            score=page_scores.get(page_number, 0.0),
        )
        for page_number in ordered_pages[:limit]
        if page_number in page_by_number
    ]


def _retrieve_vector_scored_sources(
    document: Document,
    question: str,
    limit: int,
) -> list[ScoredSource]:
    """Rank report pages by semantic similarity alone."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    model = os.getenv("LOCAL_EMBEDDING_MODEL", EMBEDDING_MODEL_DEFAULT)
    ranked_pages = _semantic_page_scores(document, question, model)
    page_text = {page.page_number: page.text for page in document.pages}
    query_terms = _retrieval_query_terms(question)
    return [
        ScoredSource(
            source=SourceExcerpt(
                page_number=page_number,
                excerpt=_make_excerpt(page_text[page_number], query_terms),
            ),
            score=similarity,
        )
        for page_number, similarity in ranked_pages[:limit]
        if page_number in page_text
    ]


def _retrieve_bm25_scored_sources(
    document: Document,
    question: str,
    limit: int = MAX_SOURCES,
) -> list[ScoredSource]:
    """Rank report pages and return excerpts with uncalibrated BM25 scores."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    query_terms = _retrieval_query_terms(question)
    if not query_terms:
        return []

    tokenized_pages = {page.page_number: _tokens(page.text) for page in document.pages}
    page_count = len(document.pages)
    total_tokens = sum(len(tokens) for tokens in tokenized_pages.values())
    average_page_length = max(total_tokens / page_count, 1.0) if page_count else 1.0
    document_frequency: Counter[str] = Counter(
        token for tokens in tokenized_pages.values() for token in set(tokens)
    )

    ranked_pages: list[tuple[float, int, str]] = []
    for page in document.pages:
        score = _bm25_score(
            query_terms=query_terms,
            page_tokens=tokenized_pages[page.page_number],
            document_frequency=document_frequency,
            page_count=page_count,
            average_page_length=average_page_length,
        )
        if score > 0:
            ranked_pages.append((score, page.page_number, page.text))

    ranked_pages.sort(key=lambda item: (-item[0], item[1]))
    sources = [
        ScoredSource(
            source=SourceExcerpt(
                page_number=page_number,
                excerpt=_make_excerpt(text, query_terms),
            ),
            score=score,
        )
        for score, page_number, text in ranked_pages[:limit]
    ]
    return sources


def retrieve_scored_sources(
    document: Document,
    question: str,
    limit: int = MAX_SOURCES,
) -> list[ScoredSource]:
    """Retrieve pages with BM25, vector similarity, or both."""
    provider = os.getenv("RETRIEVAL_PROVIDER", "bm25").strip().lower()
    if provider == "bm25":
        return _retrieve_bm25_scored_sources(document, question, limit)
    if provider == "hybrid":
        return _retrieve_hybrid_scored_sources(document, question, limit)
    if provider == "vector":
        return _retrieve_vector_scored_sources(document, question, limit)
    raise ValueError("RETRIEVAL_PROVIDER must be 'bm25', 'vector', or 'hybrid'.")


def retrieve_sources(
    document: Document,
    question: str,
    limit: int = MAX_SOURCES,
) -> list[SourceExcerpt]:
    """Rank report pages using BM25 and return supporting text excerpts."""
    return [result.source for result in retrieve_scored_sources(document, question, limit=limit)]
