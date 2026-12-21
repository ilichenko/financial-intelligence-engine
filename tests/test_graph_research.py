from app.services.graph_research import research_largest_cost_increase
from app.services.knowledge_graph import GraphNode, ResearchGraph
from app.services.metric_matching import canonical_metric


def _graph(cost_rows, risks=None):
    graph = ResearchGraph()
    company_id = "company:apple"
    report_id = "report:apple-fy2026"
    graph.add_node(GraphNode(company_id, "company", {"name": "Apple"}))
    graph.add_node(
        GraphNode(
            report_id,
            "report",
            {
                "document_id": "apple-fy2026",
                "filename": "apple-fy2026.pdf",
                "fiscal_year": "2026",
            },
        )
    )
    graph.add_edge(company_id, "has_report", report_id)

    fact_number = 0
    for label, entries in cost_rows:
        for year, raw_value, unit_context, page_number in entries:
            fact_number += 1
            period_id = f"period:apple:{year}"
            graph.add_node(
                GraphNode(
                    period_id,
                    "fiscal_period",
                    {
                        "company_id": company_id,
                        "reported_label": year,
                    },
                )
            )
            graph.add_edge(report_id, "covers_period", period_id)
            fact_id = f"fact:{fact_number}"
            graph.add_node(
                GraphNode(
                    fact_id,
                    "financial_fact",
                    {
                        "metric": canonical_metric(label),
                        "reported_label": label,
                        "period_label": year,
                        "raw_value": raw_value,
                        "value_type": "amount",
                        "unit_context": unit_context,
                        "page_number": page_number,
                    },
                )
            )
            graph.add_edge(report_id, "reports_fact", fact_id)
            graph.add_edge(fact_id, "for_period", period_id)
            page_id = f"page:apple-fy2026:{page_number}"
            graph.add_node(
                GraphNode(
                    page_id,
                    "evidence_page",
                    {
                        "report_id": "apple-fy2026",
                        "page_number": page_number,
                    },
                )
            )
            graph.add_edge(page_id, "belongs_to", report_id)
            graph.add_edge(fact_id, "supported_by", page_id)

    for index, (page_number, text) in enumerate(risks or [], start=1):
        risk_id = f"risk:{index}"
        page_id = f"page:apple-fy2026:{page_number}"
        graph.add_node(GraphNode(risk_id, "risk_mention", {"text": text}))
        graph.add_node(
            GraphNode(
                page_id,
                "evidence_page",
                {
                    "report_id": "apple-fy2026",
                    "page_number": page_number,
                },
            )
        )
        graph.add_edge(report_id, "discloses_risk", risk_id)
        graph.add_edge(risk_id, "supported_by", page_id)
    return graph


def _complete_rows():
    return [
        (
            "Total cost of sales",
            [
                ("2025", "220,960", "(in millions)", 35),
                ("2026", "245,232", "(in millions)", 35),
            ],
        ),
        (
            "Research and development",
            [
                ("2025", "34,550", "(in millions)", 35),
                ("2026", "45,765", "(in millions)", 35),
            ],
        ),
    ]


def test_query_finds_largest_increase_and_cited_risk():
    graph = _graph(
        _complete_rows(),
        risks=[(9, "Supply disruptions may increase the company's cost of sales.")],
    )

    result = research_largest_cost_increase(graph)

    assert result["status"] == "answered"
    winner = result["winners"][0]
    assert winner["reported_label"] == "Total cost of sales"
    assert winner["increase"] == "24272"
    assert winner["start_pages"] == winner["end_pages"] == [35]
    assert winner["risks"][0]["page_number"] == 9


def test_query_abstains_when_a_cost_line_is_missing_a_year():
    rows = _complete_rows()
    rows[0][1].pop()

    result = research_largest_cost_increase(_graph(rows))

    assert result["status"] == "insufficient_evidence"
    assert "missing FY2025 or FY2026 value for Total cost of sales" in result["issues"][0]
    assert "winners" not in result


def test_query_abstains_when_cost_values_use_different_scales():
    rows = _complete_rows()
    rows[0] = (
        "Total cost of sales",
        [
            ("2025", "220,960", "(in millions)", 35),
            ("2026", "245,232,000", "(in thousands)", 35),
        ],
    )

    result = research_largest_cost_increase(_graph(rows))

    assert result["status"] == "insufficient_evidence"
    assert "incompatible units for Total cost of sales" in result["issues"][0]


def test_query_abstains_when_duplicate_source_values_conflict():
    rows = _complete_rows()
    rows[0][1].append(("2026", "250,000", "(in millions)", 42))

    result = research_largest_cost_increase(_graph(rows))

    assert result["status"] == "insufficient_evidence"
    assert "conflicting values for Total cost of sales" in result["issues"][0]


def test_query_reports_missing_risk_evidence_without_inventing_a_risk():
    result = research_largest_cost_increase(_graph(_complete_rows()))

    assert result["status"] == "partial"
    assert result["winners"][0]["risks"] == []
    assert result["winners"][0]["risk_status"] == "no_matching_risk_evidence"
    assert "no extracted risk passages" in result["winners"][0]["risk_reason"]


def test_query_does_not_link_an_unrelated_risk_passage():
    graph = _graph(
        _complete_rows(),
        risks=[(12, "The company faces privacy and cybersecurity threats to customer data.")],
    )

    result = research_largest_cost_increase(graph)

    assert result["status"] == "partial"
    assert result["winners"][0]["risks"] == []
    assert "none matched the cost-line wording" in result["winners"][0]["risk_reason"]
