"""Validate model claims, quotes, units, and periods against retrieved text."""

import re
from decimal import Decimal, InvalidOperation

from pydantic import BaseModel, ConfigDict, Field

from app.schemas.answers import AnswerResponse, FinancialFact, SourceExcerpt
from app.services.metric_matching import canonical_metric

ABSTENTION = "The retrieved excerpts do not provide enough evidence to answer this question."


class NumericEvidence(BaseModel):
    """Source text backing one numeric claim in an answer."""

    model_config = ConfigDict(extra="forbid")

    value: str
    metric: str
    unit: str
    period: str
    page_number: int
    quote: str = Field(max_length=2500)


class ClaimEvidence(BaseModel):
    """Exact source passage backing one answer sentence."""

    model_config = ConfigDict(extra="forbid")

    claim: str = Field(max_length=1200)
    page_number: int
    quote: str = Field(max_length=2500)


class ModelAnswer(BaseModel):
    """Strict output shape requested from cloud and local models."""

    model_config = ConfigDict(extra="forbid")

    can_answer: bool
    answer: str
    cited_pages: list[int]
    numeric_evidence: list[NumericEvidence]
    claim_evidence: list[ClaimEvidence]


_MONTH_DATE_RE = re.compile(
    r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)
_TABLE_MONTH_DATE_RE = re.compile(
    r"\b(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
    r"\s+\d{1,2},?\s+(?:19|20)\d{2}\b",
    re.IGNORECASE,
)


def _build_answer(
    draft: ModelAnswer,
    sources: list[SourceExcerpt],
    method: str,
    question: str,
    require_claim_evidence: bool = False,
) -> AnswerResponse:
    """Validate model citations against retrieved pages before returning them."""
    draft.answer = _strip_model_metadata(draft.answer)
    sources_by_page = {source.page_number: source for source in sources}
    cited_pages = list(
        dict.fromkeys(
            page_number for page_number in draft.cited_pages if page_number in sources_by_page
        )
    )
    if require_claim_evidence:
        cited_pages = list(
            dict.fromkeys(
                cited_pages
                + [
                    item.page_number
                    for item in draft.claim_evidence
                    if item.page_number in sources_by_page
                ]
            )
        )
    if _numbers(draft.answer):
        # A model sometimes returns the validated evidence page without listing
        # it again in cited_pages. The retrieved quote is the stronger evidence
        # signal, so include that page automatically.
        cited_pages = list(
            dict.fromkeys(
                cited_pages
                + [
                    item.page_number
                    for item in draft.numeric_evidence
                    if item.page_number in sources_by_page
                ]
            )
        )
    if not draft.can_answer:
        return AnswerResponse(
            answer=ABSTENTION,
            found_evidence=False,
            sources=sources,
            method=f"{method}; model abstained",
        )
    if not draft.answer.strip() or not cited_pages:
        reason = "empty answer" if not draft.answer.strip() else "no valid retrieved-page citation"
        return AnswerResponse(
            answer=ABSTENTION,
            found_evidence=False,
            sources=sources,
            method=f"{method}; {reason}",
        )

    scope_failure = _answer_scope_failure(
        question, draft.answer, [sources_by_page[p] for p in cited_pages]
    )
    if scope_failure:
        return AnswerResponse(
            answer=ABSTENTION,
            found_evidence=False,
            sources=sources,
            method=f"{method}; answer scope verification failed: {scope_failure}",
        )

    if require_claim_evidence:
        claim_failure = _claim_evidence_failure(draft, sources, cited_pages)
        if claim_failure:
            return AnswerResponse(
                answer=ABSTENTION,
                found_evidence=False,
                sources=sources,
                method=f"{method}; claim verification failed: {claim_failure}",
            )

    numeric_failure = _numeric_claim_failure(draft, question, sources, set(cited_pages))
    if numeric_failure:
        return AnswerResponse(
            answer=ABSTENTION,
            found_evidence=False,
            sources=sources,
            method=f"{method}; numeric verification failed: {numeric_failure}",
        )

    if _numbers(draft.answer) and draft.numeric_evidence:
        # Keep numeric answers' citations limited to pages with validated
        # numeric evidence, dropping unrelated pages the model may over-cite.
        answer_numbers = _numbers(draft.answer)
        unique_evidence: list[NumericEvidence] = []
        seen_evidence: set[tuple[tuple[str, ...], str, str]] = set()
        for item in draft.numeric_evidence:
            matched_values = tuple(sorted(_numbers(item.value) & answer_numbers))
            if not matched_values:
                continue
            evidence_key = (
                matched_values,
                " ".join(item.metric.casefold().split()),
                " ".join(item.period.casefold().split()),
            )
            if evidence_key in seen_evidence:
                continue
            seen_evidence.add(evidence_key)
            unique_evidence.append(item)
        cited_pages = list(
            dict.fromkeys(
                item.page_number for item in unique_evidence if item.page_number in sources_by_page
            )
        )
        # Notes tables often inherit their scale from the notes-section heading
        # printed on its opening page rather than repeating it on every page.
        cited_pages.extend(_inherited_unit_pages(unique_evidence, sources))
        cited_pages = list(dict.fromkeys(cited_pages))

    return AnswerResponse(
        answer=draft.answer.strip(),
        found_evidence=True,
        sources=[sources_by_page[page_number] for page_number in cited_pages],
        method=method,
        financial_facts=_verified_numeric_facts(draft, sources),
    )


def _claim_evidence_failure(
    draft: ModelAnswer,
    sources: list[SourceExcerpt],
    cited_pages: list[int],
) -> str | None:
    """Check that each narrative answer sentence has a quote on a cited page."""
    sentences = [
        sentence.strip()
        for sentence in re.split(r"(?<=[.!?])\s+", draft.answer.strip())
        if sentence.strip()
    ]
    by_page = {source.page_number: source.excerpt for source in sources}
    supported_claims: set[str] = set()
    for item in draft.claim_evidence:
        if item.page_number not in cited_pages or item.page_number not in by_page:
            continue
        source_text = _normalized_text(by_page[item.page_number])
        quote = _normalized_text(item.quote)
        claim = _normalized_text(item.claim)
        if quote and quote in source_text and claim:
            supported_claims.add(claim)
    if not sentences or any(
        _normalized_text(sentence) not in supported_claims for sentence in sentences
    ):
        return "an answer sentence has no exact quoted source evidence"
    return None


def _verified_numeric_facts(
    draft: ModelAnswer, sources: list[SourceExcerpt]
) -> list[FinancialFact]:
    """Convert verifier-approved model evidence into comparable report facts."""
    source_pages = {source.page_number for source in sources}
    facts: list[FinancialFact] = []
    seen: set[tuple[str, str, str, str]] = set()
    answer_numbers = set(_numbers(draft.answer))
    for item in draft.numeric_evidence:
        if item.page_number not in source_pages:
            continue
        if not (_numbers(item.value) & answer_numbers):
            continue
        year_match = re.search(r"\b(?:19|20)\d{2}\b", item.period)
        if year_match is None:
            continue
        metric = (
            canonical_metric(item.metric)
            or re.sub(r"[^a-z0-9]+", " ", item.metric.casefold()).strip()
        )
        unit_text = " ".join(item.unit.casefold().split())
        if unit_text in {"percent", "percentage", "%", "percentage points"}:
            unit = "percentage_points"
            is_percentage = True
        elif re.search(r"\bmillions?\b", unit_text):
            unit = "million"
            is_percentage = False
        elif re.search(r"\bthousands?\b", unit_text):
            unit = "thousand"
            is_percentage = False
        elif unit_text in {"$", "dollar", "dollars", "usd", "us dollars", "currency"}:
            unit = None
            is_percentage = False
        else:
            unit = unit_text or None
            is_percentage = False
        raw_value = " ".join(item.value.split())
        currency_match = re.match(r"([$€£¥])\s*", raw_value)
        currency_symbol: str | None
        if currency_match is None and unit_text in {"$", "dollar", "dollars", "usd", "us dollars"}:
            currency_symbol = "$"
        else:
            currency_symbol = currency_match.group(1) if currency_match else None
        key = (metric, year_match.group(0), raw_value, unit or "")
        if key in seen:
            continue
        seen.add(key)
        facts.append(
            FinancialFact(
                metric=metric,
                fiscal_year=year_match.group(0),
                raw_value=raw_value,
                unit=unit,
                currency_symbol=currency_symbol,
                is_percentage=is_percentage,
                page_number=item.page_number,
                unit_context=item.unit,
            )
        )
    return facts


def _answer_scope_failure(
    question: str, answer: str, cited_sources: list[SourceExcerpt]
) -> str | None:
    """Check that cited text answers the specific requested metric scope."""
    question_text = question.casefold()
    calendar_year = re.search(r"\bcalendar\s+year\s+((?:19|20)\d{2})\b", question_text)
    if calendar_year:
        # A fiscal column labeled 2025 is not evidence for calendar-year 2025.
        # Require the cited text itself to explicitly identify that calendar period.
        explicit_calendar_period = re.compile(
            rf"\bcalendar\s+year\s+(?:ended\s+)?{calendar_year.group(1)}\b",
            re.IGNORECASE,
        )
        calendar_year_end = re.compile(
            rf"\byears?\s+ended\s+(?:as\s+of\s+)?(?:December\s+31|12/31)[,\s]+{calendar_year.group(1)}\b",
            re.IGNORECASE,
        )
        if not any(
            explicit_calendar_period.search(source.excerpt)
            or calendar_year_end.search(source.excerpt)
            for source in cited_sources
        ):
            return "cited source does not identify the requested calendar-year period"

    if re.search(r"\b(?:how\s+many|number\s+of)\b", question_text) and re.search(
        r"\b(?:retail\s+)?stores?\b", question_text
    ):
        if not any(
            re.search(r"\b(?:stores?|store locations?)\b", source.excerpt, re.I)
            for source in cited_sources
        ):
            return "cited source does not support a store-count answer"
    if (
        re.search(r"\b(?:average|mean|median)\b", question_text)
        and re.search(r"\b(?:delivery|delivered|shipping|arrival|arrive)\b", question_text)
        and re.search(r"\b(?:time|duration|days?|hours?)\b", question_text)
    ):
        # A promise such as "delivered within two days" is not a measured
        # average. Require an explicit statistical term tied to delivery time
        # in the cited source, regardless of how the model phrases its answer.
        direct_measure = re.compile(
            r"\b(?:average|mean|median)\b.{0,100}\b(?:delivery|delivered|shipping|arrival)\b"
            r".{0,100}\b(?:time|duration|days?|hours?)\b|"
            r"\b(?:delivery|delivered|shipping|arrival)\b.{0,100}"
            r"\b(?:average|mean|median)\b.{0,100}\b(?:time|duration|days?|hours?)\b",
            re.IGNORECASE | re.DOTALL,
        )
        if not any(direct_measure.search(source.excerpt) for source in cited_sources):
            return "cited source does not disclose an average delivery-time measure"
    return None


def _strip_model_metadata(answer: str) -> str:
    """Remove accidental evidence/citation footers already represented by the API."""
    answer = re.sub(
        r"(?im)^\s*\*{0,2}(?:numeric evidence|cited pages)\*{0,2}\s*:\s*.*$",
        "",
        answer,
    )
    return answer.strip()


def _number_sequence(text: str) -> list[str]:
    """Extract ordered numeric values, excluding page/date labels."""
    import re

    # Page references are citation metadata rather than financial claims.
    text = re.sub(r"\b(?:pdf\s+)?p(?:age)?s?\.?\s*\d+\b", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(?:form\s+)?8[\s\-‐‑‒–—−]?k\b", " ", text, flags=re.IGNORECASE)
    values = []
    month_names = (
        "jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|"
        "jul(?:y)?|aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?"
    )
    for match in re.finditer(r"(?<![A-Za-z])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?", text):
        raw = match.group(0)
        if raw.isdigit() and 1900 <= int(raw) <= 2100:
            continue  # years are period labels, not standalone financial claims
        prefix = text[: match.start()]
        suffix = text[match.end() :]
        if (
            raw.isdigit()
            and 1 <= int(raw) <= 31
            and re.search(rf"\b(?:{month_names})\s+$", prefix, re.IGNORECASE)
            and re.match(r"\s*,?\s*(?:19|20)\d{2}\b", suffix)
        ):
            continue  # day numbers inside dates are period labels
        values.append(raw.replace(",", ""))
    return values


def _numbers(text: str) -> set[str]:
    """Extract numeric values, normalizing thousands separators but not decimals."""
    return set(_number_sequence(text))


def _concept_token(token: str) -> str:
    """Normalize simple inflections for conservative question-to-quote matching."""
    if len(token) > 5 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 6 and token.endswith("ing"):
        return token[:-3] + "e"
    if len(token) > 5 and token.endswith("ed"):
        return token[:-2] + "e"
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def _query_concepts(question: str) -> set[str]:
    """Keep metric/topic words while dropping question and period boilerplate."""
    stop_words = {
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
        "s",
        "did",
        "do",
        "does",
        "for",
        "from",
        "had",
        "has",
        "have",
        "how",
        "in",
        "into",
        "is",
        "it",
        "its",
        "of",
        "on",
        "or",
        "the",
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
        "your",
        "much",
        "many",
        "each",
        "per",
        "during",
        "ended",
        "year",
        "years",
        "fiscal",
        "annual",
        "quarter",
        "quarterly",
        "month",
        "months",
        "day",
        "days",
        "change",
        "changed",
        "increase",
        "increased",
        "decrease",
        "decreased",
        "trend",
        "compare",
        "compared",
        "versus",
        "between",
        "happen",
        "happened",
        "report",
        "reported",
        "company",
        "firm",
        "balance",
        "amount",
        "figure",
        "value",
    }
    months = {
        "january",
        "february",
        "march",
        "april",
        "may",
        "june",
        "july",
        "august",
        "september",
        "october",
        "november",
        "december",
    }
    concepts = set()
    for match in re.finditer(r"[A-Za-z]+", question):
        raw = match.group(0)
        token = raw.casefold()
        if raw[0].isupper() or token in stop_words or token in months:
            continue
        concepts.add(_concept_token(token))
    return concepts


def _quote_supports_question_concept(question: str, quote: str, metric: str = "") -> bool:
    """Tie a numeric source row to the question through its stated metric label."""
    if not _metric_scope_matches_question(question, quote, metric):
        return False
    concepts = _query_concepts(question)
    if not concepts:
        return True
    quote_terms = {_concept_token(token) for token in re.findall(r"[A-Za-z]+", quote.casefold())}
    required_modifiers = {
        "total",
        "net",
        "gross",
        "operating",
        "current",
        "average",
        "adjusted",
        "common",
        "attributable",
        "diluted",
        "basic",
        "segment",
        "executive",
    }
    metric_terms = {_concept_token(token) for token in re.findall(r"[A-Za-z]+", metric.casefold())}
    # Require a metric label to share meaningful language with both the quote
    # and the question, while allowing common paraphrases in row labels.
    if metric_terms and not metric_terms.intersection(quote_terms):
        return False
    topics = concepts - required_modifiers
    if topics and not topics.intersection(metric_terms | quote_terms):
        return False

    # Scope qualifiers must stay attached to their nearby metric. This rejects
    # "loans held for sale" for a question about "total loans", while allowing
    # a second evidence item for CapEx in a question that also asks about net
    # operating cash flow.
    question_words = [
        _concept_token(token) for token in re.findall(r"[A-Za-z]+", question.casefold())
    ]
    ignored = {
        "what",
        "how",
        "much",
        "many",
        "was",
        "were",
        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "for",
        "in",
        "at",
        "by",
        "to",
        "from",
        "did",
        "s",
        "does",
        "do",
        "is",
        "are",
        "it",
        "its",
        "with",
        "as",
        "on",
        "balance",
        "amount",
        "figure",
        "value",
        "reported",
        "company",
    }
    for index, word in enumerate(question_words):
        if word not in required_modifiers:
            continue
        neighbors = [
            question_words[position]
            for position in (index - 1, index + 1)
            if 0 <= position < len(question_words)
            and question_words[position] not in ignored
            and question_words[position] not in required_modifiers
        ]
        if any(neighbor in metric_terms or neighbor in quote_terms for neighbor in neighbors):
            if word == "segment":
                # Segment scope may be stated by a nearby table heading rather
                # than repeated in the metric's row label.
                if word not in quote_terms:
                    return False
            elif word == "executive":
                # A general membership-fee total cannot answer a question about
                # the Executive membership tier specifically.
                if word not in quote_terms:
                    return False
            elif word == "total" and "loan" in neighbors:
                # A consolidated balance-sheet row labelled "Loans" is the
                # entity-wide total even when the report omits the word total.
                if "consolidate" not in quote_terms and word not in quote_terms:
                    return False
            elif word not in quote_terms:
                return False
    return True


def _metric_scope_matches_question(question: str, quote: str, metric: str) -> bool:
    """Reject evidence that answers a neighboring metric or a broader category."""
    question_text = question.casefold()
    metric_text = metric.casefold()
    quote_text = quote.casefold()
    evidence_label = f"{metric_text} {quote_text}"

    if re.search(r"\bstore[- ]level\b", question_text) and "ebitda" in question_text:
        if "ebitda" not in evidence_label:
            return False

    if re.search(r"\b(?:revenue|revenues|sales)\b", question_text):
        named_country = re.search(
            r"\b(united states|china|canada|japan|united kingdom|south korea|"
            r"brazil|mexico|france|germany|australia)\b",
            question_text,
        )
        if named_country:
            country = re.escape(named_country.group(1))
            # Require the requested geography to label the nearby amount in
            # the evidence itself; a prose mention beside an aggregate row is
            # not enough to assign the aggregate to that country.
            if not re.search(
                rf"\b{country}\b.{{0,45}}(?:\$\s*)?\(?\s*\d[\d,]*(?:\.\d+)?",
                quote_text,
            ):
                return False

    if re.search(r"\bonline\b|\be[- ]commerce\b|\bdigital\b", question_text):
        channel_aliases = ("online", "e-commerce", "ecommerce", "digital")
        if not any(alias in metric_text for alias in channel_aliases):
            return False
        if not any(alias in quote_text for alias in channel_aliases):
            return False

    if "gross margin" in question_text and "department" in question_text:
        if not (
            "gross margin" in evidence_label
            or "gross profit margin" in evidence_label
            or ("gross profit" in quote_text and "% of net sales" in quote_text)
        ):
            return False

    merchandise_categories = (
        "appliances",
        "building materials",
        "lawn and garden",
        "lawn & garden",
        "rough plumbing",
        "decor",
        "paint",
    )
    requested_category = next(
        (category for category in merchandise_categories if category in question_text),
        None,
    )
    if "gross margin" in question_text and requested_category:
        if requested_category not in evidence_label:
            return False

    if re.search(r"\b(?:pro|pros|professional)\b", question_text) and re.search(
        r"\b(?:sales|revenue)\b", question_text
    ):
        if not re.search(r"\b(?:pro|pros|professional)\b", metric_text):
            return False

    if re.search(r"\b(?:sales|revenue)\b", question_text):
        service_scope = re.search(
            r"\b(installation|delivery|tool(?:\s+and\s+equipment)?\s+rental|"
            r"repair|extended\s+warrant(?:y|ies))\b",
            question_text,
        )
        if service_scope:
            service = service_scope.group(1)
            aliases = {
                "tool rental": ("tool rental", "tool and equipment rental"),
                "tool and equipment rental": ("tool rental", "tool and equipment rental"),
                "extended warranty": ("extended warranty", "extended warranties"),
                "extended warranties": ("extended warranty", "extended warranties"),
            }.get(service, (service,))
            if not any(alias in metric_text for alias in aliases):
                return False
            if not any(alias in quote_text for alias in aliases):
                return False

    asks_for_average_dollar_value = (
        re.search(
            r"\baverage\s+(?:(?:customer|in[- ]store)\s+)?"
            r"(?:basket|transaction|order)\s+(?:value|amount)\b|"
            r"\bspend\s+per\s+store\s+visit\b",
            question_text,
        )
        is not None
    )
    asks_for_average_ticket_amount = (
        re.search(r"\baverage\s+ticket\b", question_text) is not None
        and re.search(
            r"\b(?:growth|increase|increased|decrease|decreased|change|percent|percentage|basis points)\b",
            question_text,
        )
        is None
    )
    if asks_for_average_dollar_value or asks_for_average_ticket_amount:
        if not re.search(
            r"\b(?:average ticket|average transaction value|basket value|order value)\b",
            evidence_label,
        ):
            return False
        if not re.search(r"\$|\b(?:usd|dollars?)\b", quote_text):
            return False
        if re.search(r"\b(?:pro|professional)\b", question_text) and not re.search(
            r"\b(?:pro|professional)\b", evidence_label
        ):
            return False
        if re.search(r"\b(?:online|e-commerce|digital)\b", question_text) and not re.search(
            r"\b(?:online|e-commerce|digital)\b", evidence_label
        ):
            return False

    delivery_terms = r"\b(?:delivery|delivered|shipping|arrival|arrive)\b"
    time_terms = r"\b(?:time|duration|days?|hours?)\b"
    average_words = r"\b(?:average|mean|median)\b"
    asks_for_average_delivery_time = (
        re.search(average_words, question_text)
        and re.search(delivery_terms, question_text)
        and re.search(time_terms, question_text)
    )
    if asks_for_average_delivery_time and not (
        re.search(average_words, quote_text)
        and re.search(delivery_terms, quote_text)
        and re.search(time_terms, quote_text)
    ):
        return False

    asks_for_delivery_rate = (
        re.search(r"\b(?:percentage|percent|rate)\b", question_text)
        and re.search(r"\b(?:delivery|delivered|orders?)\b", question_text)
        and re.search(r"\b(?:within|on[- ]time|arrived|arrival)\b", question_text)
    )
    if asks_for_delivery_rate and not (
        re.search(r"(?:\d+(?:\.\d+)?\s*%|\b\d+(?:\.\d+)?\s+percent)", quote_text)
        and re.search(r"\b(?:delivery|delivered|orders?)\b", quote_text)
    ):
        return False
    named_state = re.search(
        r"\b(california|texas|florida|new york|washington|georgia|illinois|"
        r"pennsylvania|ohio|arizona|colorado|north carolina|south carolina|"
        r"virginia|michigan|new jersey|massachusetts|tennessee|oregon|nevada)\b",
        question_text,
    )
    if named_state and named_state.group(1) not in evidence_label:
        return False

    if re.search(r"\bchurn\b", question_text):
        if not re.search(r"\b(?:churn|attrition)\b", evidence_label):
            return False
    elif re.search(r"\bretention\b", question_text):
        if not re.search(
            r"\b(?:retention|retained customers?|repeat customers?|customer repeat)\b",
            evidence_label,
        ):
            return False
    elif re.search(r"\brepeat\s+(?:purchase|customer)\b|\brepurchase\b", question_text):
        if not re.search(
            r"\b(?:repeat purchase|repeat customers?|customer repeat|repurchase)\b",
            evidence_label,
        ):
            return False

    if re.search(r"\b(?:individual|specific|named)\s+(?:product|item)\b|\bsku\b", question_text):
        if re.search(r"\b(?:merchandising\s+)?department\b|\bsegment\b", evidence_label):
            return False
        # A department or segment total is not an individual item's sales.
        # Require item-level wording when the question explicitly asks for it.
        if not re.search(
            r"\b(?:sku|stock keeping unit|item number|product number|individual product|specific product)\b",
            evidence_label,
        ):
            return False

    return True


def _percentage_numbers(text: str) -> set[str]:
    return {
        match.group(1).replace(",", "")
        for match in re.finditer(
            r"(?<![A-Za-z])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:%|\bpercent(?:age)?\b)",
            text,
            re.IGNORECASE,
        )
    }


def _exact_millions_to_billions_supported(
    answer: str,
    claim: str,
    numeric_evidence: list[NumericEvidence],
) -> bool:
    """Allow exact million-to-billion display conversion backed by cited values."""
    number_pattern = re.compile(r"(?<![A-Za-z])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
    for match in number_pattern.finditer(answer):
        if match.group(0).replace(",", "") != claim:
            continue
        if not re.match(r"\s*(?:usd\s*)?billions?\b", answer[match.end() :], re.IGNORECASE):
            continue
        try:
            equivalent_millions = Decimal(match.group(0).replace(",", "")) * 1000
        except InvalidOperation:
            continue
        for item in numeric_evidence:
            if "million" not in item.unit.casefold():
                continue
            if any(Decimal(value) == equivalent_millions for value in _numbers(item.quote)):
                return True
    return False


def _evidence_value_matches_printed_scale(value: str, quote_numbers: set[str], unit: str) -> bool:
    """Accept an exact billion value when its quote prints the same amount in millions."""
    unit_text = unit.casefold()
    if "million" not in unit_text:
        return False
    value_match = re.search(
        r"(?<![A-Za-z])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)\s*(?:usd\s*)?billions?\b",
        value,
        re.IGNORECASE,
    )
    if value_match is None:
        return False
    try:
        millions = Decimal(value_match.group(1).replace(",", "")) * 1000
    except InvalidOperation:
        return False
    return any(Decimal(number) == millions for number in quote_numbers)


def _normalized_text(text: str) -> str:
    import re

    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    # PDF text and model output can encode the same hyphen with different Unicode glyphs.
    normalized = re.sub(r"[\u2010-\u2015\u2212\ufe58\ufe63\uff0d]", "-", normalized)
    # PDF text extraction sometimes inserts spaces after currency symbols,
    # while models omit them when quoting the same printed amount.
    return re.sub(r"([$€£])\s+(?=\d)", r"\1", normalized)


def _quote_is_present(quote: str, excerpt: str) -> bool:
    """Match an ordered table snippet with a bounded gap between adjacent cells."""
    import re

    def tokens(text: str) -> list[str]:
        return re.findall(r"[$€£%]|[a-z0-9]+", _normalized_text(text))

    quote_tokens = tokens(quote)
    excerpt_tokens = tokens(excerpt)
    # Currency is often specified once in a shared table header; ignore glyphs
    # in a model quote here and validate units separately below.
    quote_tokens = [token for token in quote_tokens if token not in {"$", "€", "£"}]
    if not quote_tokens:
        return False
    for start, token in enumerate(excerpt_tokens):
        if token != quote_tokens[0]:
            continue
        cursor = start + 1
        for quoted_token in quote_tokens[1:]:
            # PDF table extraction can place several neighboring cells between
            # a row label, period header, and value. Keep order, while allowing
            # those flattened table cells to be skipped.
            upper_bound = min(len(excerpt_tokens), cursor + 25)
            match = next(
                (
                    index
                    for index in range(cursor, upper_bound)
                    if excerpt_tokens[index] == quoted_token
                ),
                None,
            )
            if match is None:
                break
            cursor = match + 1
        else:
            return True
    return False


def _requested_period(question: str) -> str | None:
    import re

    text = question.casefold()
    if re.search(r"\b(full[ -]year|annual|fiscal year|fy\s*20\d{2})\b", text):
        return "annual"
    if re.search(r"\b(six[ -]month|first half|half[ -]year|six months)\b", text):
        return "six_month"
    if re.search(r"\b(quarter|quarterly|q[1-4])\b", text):
        return "quarter"
    return None


def _quote_matches_period(quote: str, requested: str | None) -> bool:
    import re

    if requested is None:
        return True
    text = quote.casefold()
    if requested == "annual":
        return (
            any(
                token in text
                for token in (
                    "full-year",
                    "full year",
                    "annual",
                    "fiscal year",
                    "twelve months",
                    "year ended",
                    "fy ",
                )
            )
            or re.search(r"\bfiscal\s*(?:year\s*)?20\d{2}\b", text) is not None
        )
    if requested == "six_month":
        return "six months" in text or "first half" in text
    return (
        any(token in text for token in ("three months", "quarter", "quarterly"))
        or re.search(r"\bq[1-4]\b", text) is not None
    )


def _period_label_is_supported(period: str, excerpt: str, requested: str | None) -> bool:
    """Match exact labels or common report-header combinations such as Q3 + year."""
    import re

    period_text = _normalized_text(period)
    source_text = _normalized_text(excerpt)
    if period_text in source_text:
        return True

    # Report headers often split a period across a label, a date, and year columns.
    year_match = re.search(r"\b(?:19|20)\d{2}\b", period_text)
    month_match = re.search(
        r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b",
        period_text,
    )
    if year_match and month_match:
        date_components_match = (
            year_match.group(0) in source_text and month_match.group(0) in source_text
        )
        if requested is None and date_components_match:
            return True
        if requested is not None and date_components_match:
            return _quote_matches_period(period_text, requested) and _quote_matches_period(
                source_text, requested
            )

    unspecified_labels = {
        "unspecified",
        "not specified",
        "not provided",
        "previous period",
        "prior period",
        "n/a",
        "none",
    }
    if period_text in unspecified_labels:
        has_period_marker = re.search(r"\b(?:19|20)\d{2}\b", source_text) is not None or any(
            marker in source_text
            for marker in (
                "year ended",
                "months ended",
                "quarter ended",
                "quarters ended",
                "full-year",
                "full year",
                "fiscal year",
                "annual",
            )
        )
        return requested is None and not has_period_marker

    if (
        requested is None
        and period_text in {"previous year", "prior year", "current year", "this year"}
        and re.search(
            r"\bfrom .+ to\b|\bcompared with\b|\bversus\b|\bvs\.?\b",
            source_text,
        )
    ):
        return True

    if requested is None:
        year_match = re.search(r"\b(?:19|20)\d{2}\b", period_text)
        return bool(year_match and year_match.group(0) in source_text)

    year_match = re.search(r"\b(?:19|20)\d{2}\b", period_text)
    if year_match and year_match.group(0) not in source_text:
        return False
    if (
        requested == "annual"
        and year_match
        and year_match.group(0) in source_text
        and "three months ended" not in source_text
    ):
        # Segment and footnote tables commonly use fiscal-year column labels
        # (2025, 2024, 2023) without repeating "year ended" on every page.
        return True
    period_match = _quote_matches_period(period_text, requested)
    source_has_period_kind = _quote_matches_period(source_text, requested)
    return period_match and source_has_period_kind


def _has_mixed_quarter_and_annual_columns(text: str) -> bool:
    normalized = _normalized_text(text)
    return "three months ended" in normalized and (
        "twelve months ended" in normalized or "year ended" in normalized
    )


def _unit_is_supported(unit: str, quote: str, excerpt: str) -> bool:
    unit_text = unit.casefold().strip()
    quote_text = quote.casefold()
    excerpt_text = excerpt.casefold()
    if unit_text in {"", "unspecified", "number"}:
        return False
    if unit_text in {"billion", "billions", "bn"}:
        # Some tables use different scales for different rows. Do not mistake
        # another table's scale for this row's unit; the exact value and metric
        # must also match the quoted source row.
        return (
            "billion" in quote_text or "billion" in excerpt_text or "billed business" in quote_text
        )
    if unit_text in {"million", "millions", "mn"}:
        return "million" in quote_text or (
            "million" in excerpt_text and "billed business" not in quote_text
        )
    if "per share" in unit_text:
        return "per share" in quote_text or "per share" in excerpt_text
    aliases = {
        "percent": ("%", "percent", "percentage"),
        "percentage": ("%", "percent", "percentage"),
        "usd": ("$", "usd", "dollar"),
        "dollars": ("$", "usd", "dollar"),
        "per share": ("per share",),
        "shares": ("share",),
    }
    indicators = aliases.get(unit_text, (unit_text,))
    return any(indicator in quote_text or indicator in excerpt_text for indicator in indicators)


def _source_unit_for_quote(unit: str, quote: str, excerpt: str) -> str:
    """Recover a table's global scale when the model mislabeled the evidence unit."""
    unit_text = unit.casefold().strip()
    quote_text = quote.casefold()
    excerpt_text = excerpt.casefold()
    if (
        unit_text in {"billion", "billions", "bn"}
        and not re.search(r"\bbillions?\b", quote_text)
        and re.search(r"\(\s*(?:in\s+)?millions?\b", excerpt_text)
        and "per share" not in quote_text
    ):
        # A line-specific billions label (such as Billed Business) remains
        # authoritative over the page's general millions table header.
        if "billed business" in quote_text and re.search(
            r"billed business\s*\(\s*billions?\s*\)", excerpt_text
        ):
            return unit
        return "millions"
    return unit


def _inherited_unit_pages(
    evidence: list[NumericEvidence], sources: list[SourceExcerpt]
) -> list[int]:
    """Find an explicit notes-wide scale heading for notes-table citations."""
    sources_by_page = {source.page_number: source for source in sources}
    needs_inherited_units = any(
        (source := sources_by_page.get(item.page_number)) is not None
        and "million" in item.unit.casefold()
        and not re.search(r"\bmillions?\b", source.excerpt, re.IGNORECASE)
        and _is_notes_page_context(source, sources)
        for item in evidence
    )
    if not needs_inherited_units:
        return []
    for source in sources:
        text = source.excerpt.casefold()
        if "notes to consolidated financial statements" in text and re.search(
            r"\bamounts?\s+in\s+millions?\b", text
        ):
            return [source.page_number]
    return []


def _is_notes_page_context(source: SourceExcerpt, sources: list[SourceExcerpt]) -> bool:
    """Recognize a notes table page or the page immediately following its heading."""
    text = source.excerpt.casefold()
    if (
        re.search(r"(?:^|\s)note\s+\d+\s*[—–-]", text)
        or "disaggregated revenue" in text
        or "reportable segments" in text
    ):
        return True
    previous_page = source.page_number - 1
    previous = next(
        (candidate for candidate in sources if candidate.page_number == previous_page),
        None,
    )
    return bool(
        previous
        and re.search(
            r"(?:^|\s)note\s+\d+\s*[—–-]",
            previous.excerpt,
            re.IGNORECASE,
        )
    )


def _numeric_claim_failure(
    draft: ModelAnswer,
    question: str,
    sources: list[SourceExcerpt],
    cited_pages: set[int],
) -> str | None:
    # Markdown list indices are formatting, not financial values.
    answer_without_list_markers = re.sub(r"(?m)^\s*\d+[.)]\s+", " ", draft.answer)
    claims = _numbers(answer_without_list_markers)
    if not claims:
        return None
    available: set[str] = set()
    available_percentages: set[str] = set()
    verified_evidence: list[NumericEvidence] = []
    requested_period = _requested_period(question)
    sources_by_page = {source.page_number: source for source in sources}
    for item in draft.numeric_evidence:
        source = sources_by_page.get(item.page_number)
        if source is None:
            return "evidence page is not a retrieved page"
        if not _metric_scope_matches_question(question, item.quote, item.metric):
            return "numeric evidence does not match the requested metric scope"
        quote_numbers = _numbers(item.quote)
        value_numbers = _numbers(item.value)
        if not value_numbers or not (
            value_numbers.issubset(quote_numbers)
            or _evidence_value_matches_printed_scale(item.value, quote_numbers, item.unit)
        ):
            return "numeric evidence value does not match its quote"

        selected_source = None
        selected_unit = item.unit
        page_failures: list[str] = []
        ordered_sources = [source] + [
            candidate for candidate in sources if candidate.page_number != source.page_number
        ]
        for candidate in ordered_sources:
            if not value_numbers.issubset(_numbers(candidate.excerpt)):
                page_failures.append("numeric evidence value is not present on the cited page")
                continue
            if not item.metric.strip() or not _quote_supports_question_concept(
                question, candidate.excerpt, item.metric
            ):
                page_failures.append(
                    "numeric evidence quote does not match the question's financial topic"
                )
                continue
            if not _period_label_is_supported(item.period, candidate.excerpt, requested_period):
                page_failures.append("reported period label is not supported by the cited excerpt")
                continue
            if requested_period is not None and not _quote_matches_period(
                item.period, requested_period
            ):
                page_failures.append("evidence period does not match the requested period")
                continue
            if (
                requested_period == "annual"
                and _has_mixed_quarter_and_annual_columns(candidate.excerpt)
                and len(quote_numbers) < 4
            ):
                page_failures.append("annual table evidence quote omits some period columns")
                continue
            candidate_unit = _source_unit_for_quote(item.unit, item.quote, candidate.excerpt)
            unit_context = candidate.excerpt
            if (
                "million" in candidate_unit.casefold()
                and not re.search(r"\bmillions?\b", unit_context, re.IGNORECASE)
                and _is_notes_page_context(candidate, sources)
                and "notes to consolidated financial statements"
                in " ".join(source.excerpt.casefold() for source in sources)
            ):
                unit_context += " " + " ".join(
                    source.excerpt
                    for source in sources
                    if "notes to consolidated financial statements" in source.excerpt.casefold()
                    and re.search(
                        r"\bamounts?\s+in\s+millions?\b",
                        source.excerpt,
                        re.IGNORECASE,
                    )
                )
            if not _unit_is_supported(candidate_unit, item.quote, unit_context):
                page_failures.append("reported unit is not present in the cited excerpt")
                continue
            selected_source = candidate
            selected_unit = candidate_unit
            break

        if selected_source is None:
            return (
                page_failures[-1]
                if page_failures
                else "numeric evidence page could not be verified"
            )
        # Prefer the retrieved page that actually contains the checked value;
        # model page numbers can be wrong even when another supplied excerpt is exact.
        item.page_number = selected_source.page_number
        item.unit = selected_unit
        source = selected_source
        source_numbers = _numbers(source.excerpt)
        available.update(value_numbers)
        # A single row quote may support multiple reported period values. Count
        # those exact values only when they also occur in the retrieved source.
        available.update(quote_numbers & source_numbers)
        if requested_period == "annual" and _has_mixed_quarter_and_annual_columns(source.excerpt):
            quote_sequence = _number_sequence(item.quote)
            if len(quote_sequence) >= 4:
                # The four data cells on Apple-style statements are ordered
                # quarter current/prior, then twelve-month current/prior.
                available.update(quote_sequence[-2:])
        verified_evidence.append(item)
        # Some models list each amount in numeric_evidence but omit a percent
        # item even when the same validated table-row quote contains it.
        available_percentages.update(_percentage_numbers(item.quote))
    for claim in claims - available - available_percentages:
        if _labeled_answer_value_has_source(
            draft.answer, claim, verified_evidence, sources_by_page
        ):
            available.add(claim)
    if not claims.issubset(available):
        unmatched = sorted(claims - available - available_percentages)
        unmatched = [
            claim
            for claim in unmatched
            if not _exact_millions_to_billions_supported(draft.answer, claim, verified_evidence)
        ]
        if not unmatched:
            return None
        return "answer values lack matching numeric evidence: " + ", ".join(unmatched)
    return None


def _labeled_answer_value_has_source(
    answer: str,
    claim: str,
    evidence: list[NumericEvidence],
    sources_by_page: dict[int, SourceExcerpt],
) -> bool:
    """Verify additional values when the answer labels them against a cited table."""
    ignored = {
        "a",
        "an",
        "and",
        "as",
        "at",
        "by",
        "each",
        "for",
        "from",
        "in",
        "million",
        "millions",
        "billion",
        "billions",
        "percent",
        "percentage",
        "the",
        "to",
        "was",
        "were",
        "with",
        "usd",
        "dollars",
        "year",
        "fiscal",
    }
    number_pattern = re.compile(r"(?<![A-Za-z])(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?")
    for line in answer.splitlines():
        for match in number_pattern.finditer(line):
            if match.group(0).replace(",", "") != claim:
                continue
            label_terms = {
                _concept_token(token)
                for token in re.findall(r"[A-Za-z]+", line[: match.start()].casefold())
                if token not in ignored
            }
            if not label_terms:
                continue
            for item in evidence:
                source = sources_by_page.get(item.page_number)
                if source is None or claim not in _numbers(source.excerpt):
                    continue
                source_terms = {
                    _concept_token(token)
                    for token in re.findall(r"[A-Za-z]+", source.excerpt.casefold())
                }
                if label_terms.issubset(source_terms):
                    return True
    return False
