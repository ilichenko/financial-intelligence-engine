"""Deterministic multi-hop research over the in-process report graph."""

import re
from decimal import Decimal, InvalidOperation
from typing import TypedDict

from typing_extensions import NotRequired

from app.services.knowledge_graph import GraphNode, ResearchGraph

_COST_METRICS = {
    "cost of sales",
    "research and development",
    "selling general and administrative",
}


class RiskMatch(TypedDict):
    """A cited risk sentence scored by its overlap with a cost topic."""

    text: str
    page_number: int
    matched_terms: list[str]
    score: int


class _ExpenseGroup(TypedDict):
    label: str
    metric: str
    unit_context: str
    periods: dict[str, list[tuple[Decimal, str, list[int]]]]


class _CostIncreaseCandidate(TypedDict):
    company: str
    report_id: str
    filename: str
    report_fiscal_year: str
    metric: str
    reported_label: str
    start_period: str
    end_period: str
    start_value: str
    end_value: str
    increase: Decimal
    unit_scale: str
    unit_context: str
    start_pages: list[int]
    end_pages: list[int]
    risks: NotRequired[list[RiskMatch]]
    risk_status: NotRequired[str]
    risk_reason: NotRequired[str]


def _links(graph: ResearchGraph) -> dict[tuple[str, str], list[str]]:
    index: dict[tuple[str, str], list[str]] = {}
    for edge in graph.edges:
        index.setdefault((edge.source_id, edge.relation), []).append(edge.target_id)
    return index


def _amount(raw: str) -> Decimal | None:
    value = raw.strip().replace("−", "-")
    if value in {"", "—", "–", "-"} or "%" in value:
        return None
    negative = value.startswith("(") and value.endswith(")")
    value = value.strip("() ").replace(",", "").replace("$", "")
    try:
        parsed = Decimal(value)
    except InvalidOperation:
        return None
    return -parsed if negative else parsed


def _scale(unit_context: object) -> str | None:
    if not isinstance(unit_context, str):
        return None
    match = re.search(r"\bin\s+(thousands|millions|billions|trillions)\b", unit_context, re.I)
    return match.group(1).casefold() if match else None


def _text(amount: Decimal) -> str:
    return format(amount.normalize(), "f")


def _integer_property(properties: dict[str, object], key: str) -> int | None:
    value = properties.get(key)
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return None
    return None


def _risk_matches(
    graph: ResearchGraph,
    links: dict[tuple[str, str], list[str]],
    report_node_id: str,
    reported_label: str,
) -> list[RiskMatch]:
    terms = {
        word
        for word in re.findall(r"[a-z0-9]+", reported_label.casefold())
        if word not in {"total", "and", "of"}
    }
    matches: list[RiskMatch] = []
    for risk_id in links.get((report_node_id, "discloses_risk"), []):
        risk = graph.nodes[risk_id]
        words = set(re.findall(r"[a-z0-9]+", str(risk.properties["text"]).casefold()))
        overlap = sorted(word for word in terms if word in words or word + "s" in words)
        pages = links.get((risk_id, "supported_by"), [])
        page_number = (
            _integer_property(graph.nodes[pages[0]].properties, "page_number") if pages else None
        )
        if overlap and page_number is not None:
            matches.append(
                {
                    "text": str(risk.properties.get("text", "")),
                    "page_number": page_number,
                    "matched_terms": overlap,
                    "score": len(overlap),
                }
            )
    matches.sort(key=lambda item: (-item["score"], item["page_number"]))
    return matches[:3]


def research_largest_cost_increase(
    graph: ResearchGraph,
    company_name: str | None = None,
) -> dict[str, object]:
    """Find the largest positive latest-year cost increase and linked risks."""
    links = _links(graph)
    companies = [node for node in graph.nodes.values() if node.kind == "company"]
    company: GraphNode | None
    if company_name is None and len(companies) == 1:
        company = companies[0]
    else:
        company = next(
            (
                node
                for node in companies
                if company_name
                and str(node.properties["name"]).casefold() == company_name.casefold()
            ),
            None,
        )
    if company is None:
        return {
            "status": "insufficient_evidence",
            "reason": "Specify a company when it cannot be selected unambiguously.",
        }

    candidates: list[_CostIncreaseCandidate] = []
    issues: set[str] = set()
    for report_id in links.get((company.id, "has_report"), []):
        report = graph.nodes[report_id]
        try:
            current_year = int(str(report.properties["fiscal_year"]))
        except (KeyError, TypeError, ValueError):
            issues.add(f"{report.properties.get('filename')}: missing report fiscal year")
            continue

        # Group by the exact row label; unit scales are checked before comparison.
        groups: dict[str, _ExpenseGroup] = {}
        for fact_id in links.get((report_id, "reports_fact"), []):
            fact = graph.nodes[fact_id]
            properties = fact.properties
            if (
                properties.get("value_type") != "amount"
                or properties.get("metric") not in _COST_METRICS
            ):
                continue
            scale = _scale(properties.get("unit_context"))
            amount = _amount(str(properties.get("raw_value", "")))
            period_ids = links.get((fact_id, "for_period"), [])
            if scale is None or amount is None or not period_ids:
                issues.add(
                    f"{report.properties['filename']}: unusable value or unit for "
                    f"{properties.get('reported_label')}"
                )
                continue
            period = str(graph.nodes[period_ids[0]].properties["reported_label"])
            if not period.isdigit():
                continue
            label = str(properties["reported_label"])
            page_numbers = []
            for page_id in links.get((fact_id, "supported_by"), []):
                page_number = _integer_property(graph.nodes[page_id].properties, "page_number")
                if page_number is not None:
                    page_numbers.append(page_number)
            group = groups.setdefault(
                label.casefold(),
                {
                    "label": label,
                    "metric": str(properties["metric"]),
                    "unit_context": str(properties.get("unit_context") or ""),
                    "periods": {},
                },
            )
            group["periods"].setdefault(period, []).append((amount, scale, page_numbers))

        for group in groups.values():
            previous, current = str(current_year - 1), str(current_year)
            values = group["periods"]
            if previous not in values or current not in values:
                issues.add(
                    f"{report.properties['filename']}: missing FY{previous} or FY{current} "
                    f"value for {group['label']}"
                )
                continue
            previous_scales = {scale for _value, scale, _pages in values[previous]}
            current_scales = {scale for _value, scale, _pages in values[current]}
            if len(previous_scales) != 1 or previous_scales != current_scales:
                issues.add(
                    f"{report.properties['filename']}: incompatible units for {group['label']} "
                    f"in FY{previous}–FY{current}"
                )
                continue
            previous_amounts = {value for value, _scale, _pages in values[previous]}
            current_amounts = {value for value, _scale, _pages in values[current]}
            if len(previous_amounts) != 1 or len(current_amounts) != 1:
                issues.add(
                    f"{report.properties['filename']}: conflicting values for {group['label']} "
                    f"in FY{previous}–FY{current}"
                )
                continue
            start_value, end_value = next(iter(previous_amounts)), next(iter(current_amounts))
            increase = end_value - start_value
            if increase <= 0:
                continue
            candidates.append(
                {
                    "company": str(company.properties["name"]),
                    "report_id": str(report.properties["document_id"]),
                    "filename": str(report.properties["filename"]),
                    "report_fiscal_year": str(report.properties["fiscal_year"]),
                    "metric": group["metric"],
                    "reported_label": group["label"],
                    "start_period": previous,
                    "end_period": current,
                    "start_value": _text(start_value),
                    "end_value": _text(end_value),
                    "increase": increase,
                    "unit_scale": next(iter(previous_scales)),
                    "unit_context": group["unit_context"],
                    "start_pages": sorted(
                        {p for _v, _scale, pages in values[previous] for p in pages}
                    ),
                    "end_pages": sorted(
                        {p for _v, _scale, pages in values[current] for p in pages}
                    ),
                }
            )

    def comparisons_for(
        items: list[_CostIncreaseCandidate],
    ) -> list[dict[str, object]]:
        comparisons = []
        for candidate in sorted(items, key=lambda item: item["increase"], reverse=True):
            comparison: dict[str, object] = dict(candidate)
            comparison["increase"] = _text(candidate["increase"])
            comparison.pop("risks", None)
            comparisons.append(comparison)
        return comparisons

    if issues:
        return {
            "status": "insufficient_evidence",
            "company": company.properties["name"],
            "reason": "The largest increase cannot be established with incomplete or inconsistent cost data.",
            "partial_comparisons": comparisons_for(candidates),
            "issues": sorted(issues),
        }
    if not candidates:
        return {
            "status": "insufficient_evidence",
            "company": company.properties["name"],
            "reason": "No positive cost increase had comparable values for consecutive years.",
        }
    if len({candidate["unit_scale"] for candidate in candidates}) != 1:
        return {
            "status": "insufficient_evidence",
            "company": company.properties["name"],
            "reason": "Cost increases use different scales; no unit conversion was applied.",
            "partial_comparisons": comparisons_for(candidates),
        }

    largest = max(candidate["increase"] for candidate in candidates)
    winners = [candidate for candidate in candidates if candidate["increase"] == largest]
    for winner in winners:
        report_node_id = f"report:{winner['report_id']}"
        winner["risks"] = _risk_matches(
            graph, links, f"report:{winner['report_id']}", str(winner["reported_label"])
        )
        winner["risk_status"] = "matched" if winner["risks"] else "no_matching_risk_evidence"
        if not winner["risks"]:
            winner["risk_reason"] = (
                "The winning report has no extracted risk passages."
                if not links.get((report_node_id, "discloses_risk"))
                else "Risk passages exist, but none matched the cost-line wording."
            )
    winners.sort(key=lambda item: (str(item["filename"]), str(item["reported_label"])))
    status = "answered" if all(winner["risks"] for winner in winners) else "partial"
    return {
        "status": status,
        "company": company.properties["name"],
        "winners": [{**winner, "increase": _text(winner["increase"])} for winner in winners],
        "comparisons": comparisons_for(candidates),
        "candidates_checked": len(candidates),
        "issues": [],
        "risk_selection_note": (
            "Risk passages are ranked by shared words with the cost line and cite the same report. "
            "This link does not imply that a risk caused the cost increase."
        ),
    }
