"""Check individual profitability findings against the selected filing."""

import re
from decimal import Decimal

from app.schemas.answers import ClaimDecision, SourceExcerpt, StatementReview
from app.services.document_store import Document
from app.services.knowledge_graph import build_research_graph
from app.services.profitability_research import _decimal_value, _metric_for_label


def verify_changes(document: Document, review: StatementReview) -> None:
    """Follow report, cell, period and evidence links and recompute each delta."""
    graph = build_research_graph([document])
    links = {(e.source_id, e.relation, e.target_id) for e in graph.edges}
    for trend in review.trends:
        calc = trend.calculation
        values: list[Decimal] = []
        ids: list[str] = []
        pages: list[int] = []
        if calc and len(calc.inputs) == 2:
            for item, year in zip(calc.inputs, (trend.earlier_year, trend.later_year)):
                ref = item.source
                doc = document.document_id
                key = f"fact:{doc}:{ref.page_number}:{ref.table_index}:{ref.row_index}:{year}:{ref.value_type}"
                node = graph.nodes.get(key)
                value = _decimal_value(item.raw_value)
                period = f"period:company:{(document.company_name or 'Unspecified company').casefold()}:{year}"
                if (
                    ref.document_id != doc
                    or ref.period_label != year
                    or not node
                    or item.metric != trend.metric
                    or _metric_for_label(str(node.properties["reported_label"])) != trend.metric
                    or node.properties["raw_value"] != item.raw_value
                    or (f"report:{doc}", "reports_fact", key) not in links
                    or (key, "for_period", period) not in links
                    or (key, "supported_by", f"page:{doc}:{ref.page_number}") not in links
                    or value is None
                    or not value.is_finite()
                ):
                    continue
                ids.append(key)
                pages.append(ref.page_number)
                values.append(value)
        valid = bool(
            calc and len(values) == 2 and values[1] - values[0] == Decimal(calc.result_value)
        )
        review.claims.append(
            ClaimDecision(
                kind="calculation",
                text=trend.sentence,
                status="supported" if valid else "unsupported",
                reason="Both reported cells and the change agree."
                if valid
                else "Could not reproduce the change from linked cells.",
                pages=sorted(set(pages)),
                fact_ids=ids,
            )
        )


def check_driver(
    text: str, document: Document, review: StatementReview, sources: list[SourceExcerpt]
) -> ClaimDecision:
    """Require a full sourced sentence connecting a realized change to its cause."""
    sentence = " ".join(text.split()).strip('“”" ')
    cited = {
        s.page_number
        for s in sources
        if s.document_id in (None, document.document_id) and sentence in " ".join(s.excerpt.split())
    }
    pages = [
        p.page_number
        for p in document.pages
        if p.page_number in cited
        and re.search(r"(?:^|[.!?] )" + re.escape(sentence) + r"(?=$| )", " ".join(p.text.split()))
    ]
    lower = sentence.casefold()
    decision = ClaimDecision(
        kind="driver",
        text=sentence,
        status="unsupported",
        reason="No matching sentence on the cited page.",
        pages=pages,
    )
    if not pages:
        return decision
    trends = [
        t
        for t in review.trends
        if t.metric.lower().replace(" %", "") in lower
        and (
            "gross margin" not in t.metric.lower()
            or ("percentage" in lower or "%" in lower) == (t.metric == "Gross margin %")
        )
        and re.search(r"\b" + t.later_year + r"\b", lower)
    ]
    if not trends or len(set(re.findall(r"\b(?:19|20)\d{2}\b", lower))) > 1:
        decision.reason = "No matching metric and fiscal year."
    elif re.search(
        r"\b(may|could|might|would|can|will|risk|expect\w*|potential\w*|if)\b|did not (increase|decrease|result)|not due to",
        lower,
    ):
        decision.reason = (
            "Conditional, negative or prospective language cannot establish a realized cause."
        )
    elif re.search(
        r"\b(?:we do not disclose|was not disclosed|is not disclosed|not separately disclosed)\b",
        lower,
    ):
        decision.status = "not_disclosed"
        decision.reason = "The filing explicitly states a disclosure limit."
    else:
        for trend in trends:
            if not any(c.status == "supported" and c.text == trend.sentence for c in review.claims):
                continue
            delta = Decimal(trend.calculation.result_value) if trend.calculation else Decimal(0)
            verb = (
                r"(?:increased|grew|rose|improved)" if delta > 0 else r"(?:decreased|fell|declined)"
            )
            metric = re.escape(trend.metric.lower().replace(" %", ""))
            if delta and re.search(
                r"\b"
                + metric
                + r"(?: percentage)?\s+"
                + verb
                + r"\b[^.;!?]*?\b(?:due to|driven by|because of|attributable to)\s+\w+",
                lower,
            ):
                decision.status = "supported"
                decision.reason = (
                    "The cited sentence explains the observed direction for this metric and year."
                )
                return decision
        decision.reason = "The sentence does not directly explain the verified change."
    return decision
