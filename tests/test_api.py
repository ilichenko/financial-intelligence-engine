import base64

import pytest
from fastapi.testclient import TestClient

from app.api import routes
from app.main import app
from app.schemas.answers import (
    AnswerResponse,
    FinancialFact,
    ResearchReportAnswer,
    ResearchResponse,
    SourceExcerpt,
)
from app.schemas.research_agent import AgentLoopResult
from app.services import research
from app.services.answer_generator import AnswerGenerationError, ProviderUnavailableError
from app.services.document_store import (
    Document,
    DocumentStoreUnavailableError,
    InMemoryDocumentStore,
)
from app.services.pdf_reader import PageText
from app.services.question_answering import RetrievalProviderError
from tests.pdf_helpers import make_text_pdf

TEST_AUTH_HEADER = "Basic " + base64.b64encode(b"test-user:test-password").decode()
client = TestClient(app, headers={"Authorization": TEST_AUTH_HEADER})


@pytest.fixture(autouse=True)
def use_bm25_by_default(monkeypatch) -> None:
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "bm25")
    monkeypatch.setenv("APP_USERNAME", "test-user")
    monkeypatch.setenv("APP_PASSWORD", "test-password")
    monkeypatch.setattr(routes, "document_store", InMemoryDocumentStore())


def test_health_endpoint() -> None:
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_monitoring_requires_authentication_and_returns_counters() -> None:
    assert TestClient(app).get("/monitoring").status_code == 401
    response = client.get("/monitoring")
    assert response.status_code == 200
    assert response.json()["requests"] >= 1
    assert "model_calls" in response.json()


def test_persistent_research_endpoints_require_a_database(monkeypatch) -> None:
    monkeypatch.delenv("DATABASE_URL", raising=False)
    key = "12345678-1234-1234-1234-123456789012"
    assert client.post(f"/research/jobs/reconciliation/{key}").status_code == 503
    assert client.get(f"/research/jobs/{key}").status_code == 503
    assert (
        client.post(
            "/research/reviews", json={"document_id": key, "question": "What is revenue?"}
        ).status_code
        == 503
    )


def test_job_api_handles_unknown_report_and_job(monkeypatch) -> None:
    from app.api import job_routes

    key = "12345678-1234-1234-1234-123456789012"
    store = InMemoryDocumentStore()
    report = store.add("sample.pdf", [PageText(1, "Revenue was 100 million.")])
    monkeypatch.setenv("DATABASE_URL", "fixture")
    monkeypatch.setattr(job_routes, "PostgresDocumentStore", lambda _: store)
    monkeypatch.setattr(job_routes, "enqueue", lambda _url, _document: key)
    monkeypatch.setattr(
        job_routes,
        "get_job",
        lambda _url, job: (
            {"status": "queued", "attempts": 0, "result": None} if job == key else None
        ),
    )
    assert client.post(f"/research/jobs/reconciliation/{report.document_id}").json() == {
        "job_id": key
    }
    assert client.post(f"/research/jobs/reconciliation/{key}").status_code == 404
    assert client.get(f"/research/jobs/{key}").json()["status"] == "queued"
    assert client.get(f"/research/jobs/{report.document_id}").status_code == 404


def test_app_requires_valid_basic_authentication() -> None:
    unauthenticated = TestClient(app)
    assert unauthenticated.get("/").status_code == 401
    assert TestClient(app).get("/health").status_code == 401
    assert TestClient(app).get("/docs").status_code == 401
    assert TestClient(app).get("/openapi.json").status_code == 401
    assert TestClient(app).get("/redoc").status_code == 401
    wrong_auth = "Basic " + base64.b64encode(b"test-user:wrong-password").decode()
    response = TestClient(app, headers={"Authorization": wrong_auth}).get("/health")
    assert response.status_code == 401
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200


def test_single_report_question_openapi_contract() -> None:
    schema = client.get("/openapi.json").json()
    operation = schema["paths"]["/documents/{document_id}/questions"]["post"]
    request_schema = schema["components"]["schemas"]["AnswerRequest"]
    response_schema = schema["components"]["schemas"]["ResearchAnswerResponse"]

    assert operation["summary"] == "Ask a question about one report"
    assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/AnswerRequest"
    )
    assert operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ResearchAnswerResponse"
    )
    assert operation["responses"]["404"]["content"]["application/json"]["schema"]["$ref"].endswith(
        "/ErrorResponse"
    )
    assert request_schema["properties"]["question"]["minLength"] == 3
    assert request_schema["properties"]["question"]["maxLength"] == 1000
    assert {"answer", "found_evidence", "sources", "method", "status", "trace"}.issubset(
        response_schema["properties"]
    )


def test_single_report_question_rejects_body_outside_contract() -> None:
    too_short = client.post(
        "/documents/not-a-real-id/questions",
        json={"question": "?"},
    )
    too_long = client.post(
        "/documents/not-a-real-id/questions",
        json={"question": "q" * 1001},
    )

    assert too_short.status_code == 422
    assert too_long.status_code == 422


def test_app_fails_closed_when_auth_is_not_configured(monkeypatch) -> None:
    monkeypatch.delenv("APP_USERNAME", raising=False)
    monkeypatch.delenv("APP_PASSWORD", raising=False)

    response = TestClient(app, headers={"Authorization": TEST_AUTH_HEADER}).get("/health")

    assert response.status_code == 503
    assert "APP_USERNAME and APP_PASSWORD" in response.json()["detail"]


def test_browser_interface_is_served_at_root() -> None:
    response = client.get("/")

    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]
    assert "Financial Intelligence Engine" in response.text
    assert '<a class="skip-link" href="#research">Skip to main content</a>' in response.text
    for element_id in (
        "library",
        "overview",
        "agent-progress",
        "report-files",
        "sec-search-form",
        "url-import-form",
        "research-form",
        "single-mode",
        "compare-mode",
        "agent-mode",
        "waiting",
        "stop",
        "results",
        "guide-dialog",
    ):
        assert f'id="{element_id}"' in response.text
    assert 'aria-label="Search reports"' in response.text
    assert 'name="research-mode" type="radio" value="single" checked' in response.text
    assert 'name="research-mode" type="radio" value="compare"' in response.text
    assert 'name="research-method" type="radio" value="standard" checked' in response.text
    assert 'name="research-method" type="radio" value="agent"' in response.text
    assert '<img src="/static/logo.svg"' in response.text
    assert 'id="elapsed"' not in response.text
    assert 'id="research-status" role="status"' in response.text
    for asset in (
        "workspace.css",
        "workspace.js",
        "import.js",
        "research.js",
        "logo.svg",
        "overview.js",
    ):
        url = f"/static/{asset}"
        assert url in response.text
        resource = client.get(url)
        assert resource.status_code == 200
        if asset == "workspace.css":
            assert "@media (prefers-reduced-motion: reduce)" in resource.text
        if asset == "research.js":
            assert "Comparison not calculated" in resource.text
    assert "three.module" not in response.text
    assert "/financial-facts" in client.get("/static/overview.js").text
    assert "/research/snapshots/stream" in client.get("/static/research.js").text
    assert response.headers["cache-control"] == "no-store"
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in response.headers["content-security-policy"]


def test_workspace_settings_are_authenticated_and_only_show_public_labels(monkeypatch) -> None:
    monkeypatch.setenv("AI_PROVIDER", "local")
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "hybrid")
    assert TestClient(app).get("/workspace-settings").status_code == 401
    assert client.get("/workspace-settings").json() == {
        "answers": "Local model",
        "retrieval": "Hybrid search (BM25 + vectors)",
    }
    monkeypatch.setenv("AI_PROVIDER", "unexpected private configuration")
    assert client.get("/workspace-settings").json()["answers"] == "Unknown provider"


def test_sec_search_endpoint_returns_discovered_annual_filings(monkeypatch) -> None:
    async def fake_search(query):
        assert query == "Apple"
        return [
            {
                "company_name": "Apple Inc.",
                "form": "10-K",
                "fiscal_year": "2025",
                "filing_date": "2025-10-31",
                "filing_url": "https://www.sec.gov/Archives/filing-index.html",
                "document_url": "https://www.sec.gov/Archives/report.htm",
            }
        ]

    monkeypatch.setattr(routes, "search_annual_filings", fake_search)
    response = client.get("/reports/search?q=Apple")

    assert response.status_code == 200
    assert response.json()[0]["form"] == "10-K"
    assert response.json()[0]["fiscal_year"] == "2025"


def test_upload_and_question_return_page_cited_evidence(monkeypatch) -> None:
    pdf = make_text_pdf(
        [
            "Revenue grew by 12 percent during the year.",
            "Operating expenses increased by 15 percent due to higher staff costs.",
        ]
    )
    upload = client.post(
        "/documents",
        files={"file": ("annual-report.pdf", pdf, "application/pdf")},
    )

    assert upload.status_code == 201
    document = upload.json()
    assert document["filename"] == "annual-report.pdf"
    assert document["page_count"] == 2

    def fake_answer(question, sources, financial_tables=None):
        assert question == "Which operating expenses increased?"
        assert sources[0].page_number == 2
        return AnswerResponse(
            answer="Operating expenses increased by 15 percent.",
            found_evidence=True,
            sources=[sources[0]],
            method="test model",
        )

    monkeypatch.setattr(research, "generate_grounded_answer", fake_answer)

    answer = client.post(
        f"/documents/{document['document_id']}/questions",
        json={"question": "Which operating expenses increased?"},
    )

    assert answer.status_code == 200
    body = answer.json()
    assert set(body) == {
        "answer",
        "found_evidence",
        "sources",
        "method",
        "status",
        "run_id",
        "trace",
        "statement",
        "conflicts",
    }
    assert body["statement"] is None
    assert body["conflicts"] == []
    assert body["found_evidence"] is True
    assert body["sources"][0]["page_number"] == 2
    assert "Operating expenses increased" in body["sources"][0]["excerpt"]
    assert body["method"] == "test model"
    assert body["status"] == "accepted"
    assert body["run_id"]
    assert [entry["stage"] for entry in body["trace"]] == [
        "retrieval",
        "answer",
        "verification",
    ]
    assert body["trace"][-1]["evidence_pages"] == [2]


def test_financial_facts_endpoint_projects_saved_tables_with_provenance() -> None:
    from app.services.financial_table_parser import FinancialTableRow, PositionedYearTable

    document = routes.document_store.add(
        filename="annual-report.pdf",
        pages=[
            PageText(
                page_number=12,
                text="",
                year_tables=(
                    PositionedYearTable(
                        page_number=12,
                        years=("2025",),
                        rows=(FinancialTableRow("Total net sales", {"2025": "$ 416,161"}),),
                        unit_context="(in millions)",
                        period_kind="flow",
                    ),
                ),
            )
        ],
    )

    response = client.get(f"/documents/{document.document_id}/financial-facts")

    assert response.status_code == 200
    body = response.json()
    assert body["filename"] == "annual-report.pdf"
    assert body["facts"] == [
        {
            "metric": "net revenue",
            "reported_label": "Total net sales",
            "period_label": "2025",
            "raw_value": "$ 416,161",
            "value_type": "amount",
            "page_number": 12,
            "table_index": 1,
            "row_index": 1,
            "unit_context": "(in millions)",
            "period_kind": "flow",
            "scope": None,
        }
    ]


def test_financial_facts_endpoint_returns_404_for_missing_report() -> None:
    response = client.get("/documents/missing/financial-facts")

    assert response.status_code == 404


def test_risk_question_falls_back_to_verbatim_evidence_when_model_generation_fails(
    monkeypatch,
) -> None:
    quote = (
        "Long manufacturing lead times and uncertain supply and component availability "
        "could lead to mismatches between supply and demand."
    )
    document = Document(
        document_id="risk-report",
        filename="annual-report.pdf",
        pages=[PageText(page_number=1, text=quote)],
    )
    source = SourceExcerpt(page_number=1, excerpt=quote)

    retrieval_limits = []

    def fake_risk_sources(_document, _question, limit):
        retrieval_limits.append(limit)
        return [source]

    monkeypatch.setattr(research, "risk_sources", fake_risk_sources)

    def fail_generation(*_args, **_kwargs):
        raise research.AnswerGenerationError("invalid model JSON")

    monkeypatch.setattr(research, "generate_grounded_answer", fail_generation)

    result = research.answer_for_document(document, "What supply risk does the report describe?")

    assert result.found_evidence is True
    assert quote in result.answer
    assert result.sources[0].page_number == 1
    assert "model generation failed" in result.method
    assert "verbatim risk statements shown" in result.method
    assert retrieval_limits == [3]


def test_profitability_question_uses_staged_workflow_for_single_and_multiple_reports(
    monkeypatch,
) -> None:
    monkeypatch.setenv("AI_PROVIDER", "local")
    called_with = []

    def fake_workflow(documents, question=None):
        called_with.append(len(documents))
        report_answers = [
            ResearchReportAnswer(
                document_id=document.document_id,
                filename=document.filename,
                answer="Revenue increased across the two years.",
                found_evidence=True,
                sources=[],
                method="test workflow",
            )
            for document in documents
        ]
        return ResearchResponse(
            answer="Multi-step profitability research completed.",
            found_evidence=True,
            sources=[],
            method="test workflow",
            reports=report_answers,
        )

    def fake_driver_answer(
        document, question, source_limit=15, retrieval_query=None, allowed_pages=None
    ):
        assert "Return at most two complete sentences copied verbatim" in question
        assert source_limit == 7
        assert "primarily due to" in retrieval_query
        return AnswerResponse(
            answer="Lower component costs contributed to higher operating income.",
            found_evidence=True,
            sources=[
                SourceExcerpt(
                    page_number=2,
                    excerpt="Lower component costs contributed to higher operating income.",
                    document_id=document.document_id,
                    filename=document.filename,
                )
            ],
            method="test verified narrative",
        )

    monkeypatch.setattr(research, "research_profitability", fake_workflow)
    monkeypatch.setattr(research, "answer_for_document", fake_driver_answer)
    pdf = make_text_pdf(
        [
            "Table of Contents",
            "Item 7. Management's Discussion and Analysis. "
            "Lower component costs contributed to higher operating income.",
        ]
    )
    uploads = [
        client.post(
            "/documents",
            files={"file": (f"company-{index}.pdf", pdf, "application/pdf")},
        ).json()
        for index in (1, 2)
    ]

    single = client.post(
        f"/documents/{uploads[0]['document_id']}/questions",
        json={"question": "How has profitability changed?"},
    )
    comparison = client.post(
        "/research",
        json={
            "document_ids": [item["document_id"] for item in uploads],
            "question": "How has profitability changed?",
        },
    )

    assert single.status_code == 200
    assert single.json()["status"] == "accepted"
    assert [entry["stage"] for entry in single.json()["trace"]] == [
        "financial_analysis",
        "driver_research",
        "verification",
    ]
    assert single.json()["method"] == "test workflow; quote-verified driver claims"
    assert (
        "Lower component costs contributed to higher operating income." in single.json()["answer"]
    )
    assert single.json()["sources"][0]["page_number"] == 2
    assert comparison.status_code == 200
    assert comparison.json()["method"] == "test workflow; quote-verified driver claims"
    assert all(
        "Report-stated drivers" in report["answer"] for report in comparison.json()["reports"]
    )

    def unavailable_driver_answer(
        document, question, source_limit=15, retrieval_query=None, allowed_pages=None
    ):
        raise research.ProviderUnavailableError("model unavailable")

    monkeypatch.setattr(research, "answer_for_document", unavailable_driver_answer)
    without_model = client.post(
        "/research",
        json={
            "document_ids": [item["document_id"] for item in uploads],
            "question": "How has profitability changed?",
        },
    )
    assert without_model.status_code == 200
    assert "Driver review could not run" in without_model.json()["answer"]
    assert without_model.json()["method"] == "test workflow; no driver explanation verified"

    def rejected_driver_answer(
        document, question, source_limit=15, retrieval_query=None, allowed_pages=None
    ):
        return AnswerResponse(
            answer="The retrieved excerpts do not provide enough evidence to answer this question.",
            found_evidence=False,
            sources=[
                SourceExcerpt(
                    page_number=3,
                    excerpt="The report notes higher component costs.",
                    document_id=document.document_id,
                    filename=document.filename,
                )
            ],
            method="local model; claim verification failed: quote mismatch",
        )

    monkeypatch.setattr(research, "answer_for_document", rejected_driver_answer)
    rejected = client.post(
        "/research",
        json={
            "document_ids": [item["document_id"] for item in uploads],
            "question": "How has profitability changed?",
        },
    )
    assert rejected.status_code == 200
    assert "failed the exact-quote check" in rejected.json()["answer"]
    assert "driver claims remain unverified" in rejected.json()["answer"]
    assert rejected.json()["reports"][0]["sources"][0]["page_number"] == 3
    assert called_with == [1, 2, 2, 2]


def test_direct_driver_quote_fallback_keeps_only_explicit_realized_changes() -> None:
    report_text = (
        "Products and Services gross margin and gross margin percentage were as follows:\n"
        "2026 2025 2024 Gross margin 233,602 195,201 180,683\n"
        "Products Gross Margin\n"
        "Products gross margin increased during 2026 compared to 2025 primarily due to "
        "product mix and tariff refunds, partially offset by higher costs, including memory.\n"
        "Future gross margins can be impacted by a variety of factors due to market volatility."
    )
    document = Document(
        document_id="apple",
        filename="apple.pdf",
        pages=[PageText(page_number=30, text=report_text)],
    )
    source = SourceExcerpt(
        page_number=30,
        document_id="apple",
        filename="apple.pdf",
        excerpt=report_text,
    )

    quotes = research.direct_driver_quotes(document, [source])

    assert len(quotes) == 1
    assert quotes[0].page_number == 30
    assert quotes[0].excerpt == (
        "Products gross margin increased during 2026 compared to 2025 primarily due to "
        "product mix and tariff refunds, partially offset by higher costs, including memory."
    )
    assert "Future gross margins can be impacted" not in quotes[0].excerpt


def test_saved_report_list_returns_metadata_without_page_text() -> None:
    pdf = make_text_pdf(["Net sales were $100 million.", "Operating costs were $40 million."])
    upload = client.post(
        "/documents",
        files={"file": ("saved-report.pdf", pdf, "application/pdf")},
        data={"company_name": "Example Corp", "filing_type": "10-K", "fiscal_year": "2025"},
    )
    assert upload.status_code == 201

    response = client.get("/documents")

    assert response.status_code == 200
    assert response.json() == [
        {
            "document_id": upload.json()["document_id"],
            "filename": "saved-report.pdf",
            "page_count": 2,
            "company_name": "Example Corp",
            "filing_type": "10-K",
            "fiscal_year": "2025",
            "source_url": None,
            "metadata_confirmed": False,
        }
    ]
    assert "text" not in response.json()[0]


def test_uploaded_pdf_opens_inline_for_page_citation_review() -> None:
    pdf = make_text_pdf(["Net sales were $100 million."])
    upload = client.post(
        "/documents",
        files={"file": ("example report.pdf", pdf, "application/pdf")},
    )
    document_id = upload.json()["document_id"]

    response = client.get(f"/documents/{document_id}/pdf")

    assert response.status_code == 200
    assert response.headers["content-type"] == "application/pdf"
    assert response.headers["content-disposition"].startswith("inline;")
    assert "example%20report.pdf" in response.headers["content-disposition"]
    assert response.content == pdf

    deleted = client.delete(f"/documents/{upload.json()['document_id']}")
    assert deleted.status_code == 204
    assert client.get("/documents").json() == []
    assert client.delete(f"/documents/{upload.json()['document_id']}").status_code == 404


def test_upload_suggests_cover_metadata_and_accepts_user_confirmation() -> None:
    pdf = make_text_pdf(
        ["ACME HOLDINGS 2025 Annual Report\nForm 10-K\nFor the fiscal year ended December 31, 2025"]
    )
    upload = client.post(
        "/documents",
        files={"file": ("acme-2025.pdf", pdf, "application/pdf")},
    )

    assert upload.status_code == 201
    document = upload.json()
    assert document["metadata_suggestions"]["company_name"] == {
        "value": "ACME HOLDINGS",
        "page_number": 1,
    }
    assert document["metadata_suggestions"]["filing_type"] == {
        "value": "10-K",
        "page_number": 1,
    }
    assert document["metadata_suggestions"]["fiscal_year"] == {
        "value": "2025",
        "page_number": 1,
    }
    assert document["metadata_confirmed"] is False

    response = client.patch(
        f"/documents/{document['document_id']}/metadata",
        json={
            "company_name": "Acme Holdings, Inc.",
            "filing_type": "10-K",
            "fiscal_year": "2025",
        },
    )

    assert response.status_code == 200
    assert response.json()["company_name"] == "Acme Holdings, Inc."
    assert response.json()["metadata_confirmed"] is True


def test_single_report_answers_generic_company_statement_question(monkeypatch) -> None:
    monkeypatch.setenv("AI_PROVIDER", "local")
    pdf = make_text_pdf(
        [
            "ACME HOLDINGS\n"
            "Consolidated results of operations (in millions)\n"
            "Fiscal years ended Sep 30, 2025 Sep 30, 2024\n"
            "Net earnings attributable to Acme Holdings $ 120 $ 95"
        ]
    )
    upload = client.post(
        "/documents",
        files={"file": ("acme-report.pdf", pdf, "application/pdf")},
    )
    assert upload.status_code == 201

    answer = client.post(
        f"/documents/{upload.json()['document_id']}/questions",
        json={
            "question": (
                "What were net earnings attributable to Acme Holdings "
                "in fiscal 2025 and fiscal 2024?"
            )
        },
    )

    assert answer.status_code == 200
    body = answer.json()
    assert body["found_evidence"] is True
    assert "$120 million" in body["answer"]
    assert "$95 million" in body["answer"]
    assert [source["page_number"] for source in body["sources"]] == [1]


def test_upload_and_question_uses_second_table_on_same_page(monkeypatch, report_pdf) -> None:
    pdf_path = report_pdf("documents/validation/lowes-fy2025-annual-report.pdf")
    monkeypatch.setenv("AI_PROVIDER", "local")
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "bm25")

    upload = client.post(
        "/documents",
        files={
            "file": (
                pdf_path.name,
                pdf_path.read_bytes(),
                "application/pdf",
            )
        },
    )

    assert upload.status_code == 201
    document = upload.json()
    assert document["page_count"] == 106

    answer = client.post(
        f"/documents/{document['document_id']}/questions",
        json={"question": "What was Lowe's comprehensive income in fiscal 2025?"},
    )

    assert answer.status_code == 200
    body = answer.json()
    assert body["answer"] == "Comprehensive income was $6,945 million in fiscal 2025."
    assert body["found_evidence"] is True
    assert body["method"] == "position-aware year-column table lookup"
    assert [source["page_number"] for source in body["sources"]] == [50]


def test_research_keeps_both_values_when_report_scope_is_unknown(monkeypatch, report_pdf) -> None:
    reports = [
        report_pdf("documents/validation/target-fy2025-annual-report.pdf"),
        report_pdf("documents/validation/lowes-fy2025-annual-report.pdf"),
    ]
    monkeypatch.setenv("AI_PROVIDER", "local")
    monkeypatch.setenv("RETRIEVAL_PROVIDER", "bm25")
    uploaded = []
    for report in reports:
        response = client.post(
            "/documents",
            files={
                "file": (
                    report.name,
                    report.read_bytes(),
                    "application/pdf",
                )
            },
        )
        assert response.status_code == 201
        uploaded.append(response.json())

    comparison = client.post(
        "/research",
        json={
            "document_ids": [item["document_id"] for item in uploaded],
            "question": "What were net sales in fiscal 2025?",
        },
    )

    assert comparison.status_code == 200
    body = comparison.json()
    assert "target-fy2025-annual-report.pdf:" in body["answer"]
    assert "$104,780 million" in body["answer"]
    assert "lowes-fy2025-annual-report.pdf:" in body["answer"]
    assert "$83,674 million" in body["answer"]
    assert body["difference"] is None
    assert body["comparison_blockers"][0]["reason"] == "scope_mismatch"
    assert [report["filename"] for report in body["reports"]] == [
        "target-fy2025-annual-report.pdf",
        "lowes-fy2025-annual-report.pdf",
    ]
    assert [report["answer"] for report in body["reports"]] == [
        "Net Sales was $104,780 million in fiscal 2025.",
        "Net sales was $83,674 million in fiscal 2025.",
    ]
    assert all(report["found_evidence"] for report in body["reports"])
    assert body["found_evidence"] is True
    assert {(source["filename"], source["page_number"]) for source in body["sources"]} == {
        ("target-fy2025-annual-report.pdf", 6),
        ("lowes-fy2025-annual-report.pdf", 50),
    }
    assert {source["document_id"] for source in body["sources"]} == {
        item["document_id"] for item in uploaded
    }


def test_research_requires_two_distinct_documents() -> None:
    response = client.post(
        "/research",
        json={
            "document_ids": ["same-document", "same-document"],
            "question": "Compare net sales.",
        },
    )

    assert response.status_code == 422


def test_upload_records_identity_and_research_compares_three_reports(monkeypatch) -> None:
    monkeypatch.setenv("AI_PROVIDER", "local")
    companies = [("Alpha Inc.", "100"), ("Beta Corp.", "80"), ("Gamma Ltd.", "60")]
    uploaded = []
    for company, _ in companies:
        response = client.post(
            "/documents",
            files={
                "file": (
                    f"{company.split()[0].lower()}-fy2025.pdf",
                    make_text_pdf(["Net sales table"]),
                    "application/pdf",
                )
            },
            data={"company_name": company, "filing_type": "10-K", "fiscal_year": "2025"},
        )
        assert response.status_code == 201
        uploaded.append(response.json())
        assert response.json()["company_name"] == company
        assert response.json()["fiscal_year"] == "2025"

    amounts = {item[0]: item[1] for item in companies}

    def fake_answer(document, question):
        amount = amounts[document.company_name]
        return AnswerResponse(
            answer=f"Net sales were ${amount} million in fiscal 2025.",
            found_evidence=True,
            sources=[SourceExcerpt(page_number=1, excerpt=f"Net sales ${amount} million")],
            method="position-aware year-column table lookup",
            financial_facts=[
                FinancialFact(
                    scope="consolidated",
                    metric="net revenue",
                    fiscal_year="2025",
                    raw_value=f"$ {amount}",
                    unit="million",
                    currency_symbol="$",
                    page_number=1,
                )
            ],
        )

    monkeypatch.setattr(research, "answer_for_document", fake_answer)
    response = client.post(
        "/research",
        json={
            "document_ids": [item["document_id"] for item in uploaded],
            "question": "Compare net sales in fiscal 2025.",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert len(body["reports"]) == 3
    assert len(body["pairwise_differences"]) == 3
    assert body["comparison_blockers"] == []
    assert [item["difference_value"] for item in body["pairwise_differences"]] == ["20", "40", "20"]
    assert {report["company_name"] for report in body["reports"]} == {item[0] for item in companies}


def test_research_flags_conflicting_same_company_values_instead_of_comparing_them(
    monkeypatch,
) -> None:
    uploads = []
    for filename in ("alpha-original.pdf", "alpha-amended.pdf"):
        response = client.post(
            "/documents",
            files={"file": (filename, make_text_pdf(["Net sales table"]), "application/pdf")},
            data={"company_name": "Alpha Inc.", "filing_type": "10-K", "fiscal_year": "2025"},
        )
        assert response.status_code == 201
        uploads.append(response.json())

    values = {"alpha-original.pdf": "100", "alpha-amended.pdf": "105"}

    def fake_answer(document, question):
        amount = values[document.filename]
        return AnswerResponse(
            answer=f"Net sales were ${amount} million in fiscal 2025.",
            found_evidence=True,
            sources=[SourceExcerpt(page_number=1, excerpt=f"Net sales ${amount} million")],
            method="position-aware year-column table lookup",
            financial_facts=[
                FinancialFact(
                    scope="consolidated",
                    metric="net revenue",
                    fiscal_year="2025",
                    raw_value=f"$ {amount}",
                    unit="million",
                    currency_symbol="$",
                    page_number=1,
                )
            ],
        )

    monkeypatch.setattr(research, "answer_for_document", fake_answer)
    response = client.post(
        "/research",
        json={
            "document_ids": [item["document_id"] for item in uploads],
            "question": "Compare net sales in fiscal 2025.",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["pairwise_differences"] == []
    assert body["comparison_blockers"][0]["reason"] == "conflicting_filings"
    assert body["conflicts"] == [
        {
            "company_name": "Alpha Inc.",
            "metric": "net revenue",
            "fiscal_year": "2025",
            "document_ids": [item["document_id"] for item in uploads],
            "filenames": ["alpha-original.pdf", "alpha-amended.pdf"],
            "values": ["$ 100", "$ 105"],
            "unit": "million",
        }
    ]


def test_research_marks_comparison_incomplete_when_one_report_lacks_evidence(
    monkeypatch,
) -> None:
    first_upload = client.post(
        "/documents",
        files={
            "file": (
                "has-data.pdf",
                make_text_pdf(["Net sales were $100 million."]),
                "application/pdf",
            )
        },
    )
    second_upload = client.post(
        "/documents",
        files={
            "file": (
                "no-data.pdf",
                make_text_pdf(["The report discusses operations."]),
                "application/pdf",
            )
        },
    )
    ids = [first_upload.json()["document_id"], second_upload.json()["document_id"]]

    def fake_answer(document, question):
        if document.filename == "has-data.pdf":
            return AnswerResponse(
                answer="Net sales were $100 million in fiscal 2025.",
                found_evidence=True,
                sources=[
                    SourceExcerpt(
                        page_number=1,
                        excerpt="Net sales were $100 million.",
                        document_id=document.document_id,
                        filename=document.filename,
                    )
                ],
                method="test table lookup",
            )
        return AnswerResponse(
            answer="The retrieved excerpts do not provide enough evidence to answer this question.",
            found_evidence=False,
            sources=[
                SourceExcerpt(
                    page_number=1,
                    excerpt="The report discusses operations.",
                    document_id=document.document_id,
                    filename=document.filename,
                )
            ],
            method="test abstention",
        )

    monkeypatch.setattr(research, "answer_for_document", fake_answer)
    response = client.post(
        "/research",
        json={
            "document_ids": ids,
            "question": "Compare net sales in fiscal 2025.",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["found_evidence"] is False
    assert body["difference"] is None
    assert body["comparison_blockers"][0]["reason"] == "missing_evidence"
    assert "did not provide accepted evidence" in body["comparison_blockers"][0]["message"]
    assert [report["found_evidence"] for report in body["reports"]] == [True, False]
    assert "No supported answer was found in this report" in body["answer"]
    assert "no cross-report difference was calculated" in body["answer"]
    assert "Difference:" not in body["answer"]
    assert [source["filename"] for source in body["sources"]] == ["has-data.pdf"]


def test_research_narrative_summary_maps_citations_back_to_each_report(
    monkeypatch,
) -> None:
    monkeypatch.setenv("AI_PROVIDER", "local")
    first_upload = client.post(
        "/documents",
        files={
            "file": (
                "report-a.pdf",
                make_text_pdf(["Risks include supply-chain disruption and shipping delays."]),
                "application/pdf",
            )
        },
    )
    second_upload = client.post(
        "/documents",
        files={
            "file": (
                "report-b.pdf",
                make_text_pdf(["Risks include higher interest rates and credit losses."]),
                "application/pdf",
            )
        },
    )
    uploaded = [first_upload.json(), second_upload.json()]

    def fake_summary(question, sources):
        assert question.startswith("Compare")
        assert [source.page_number for source in sources] == [1001, 2001]
        assert "report-a.pdf" in sources[0].excerpt
        assert "report-b.pdf" in sources[1].excerpt
        return AnswerResponse(
            answer=(
                "Report A emphasizes supply-chain disruption, while Report B emphasizes "
                "interest-rate and credit risks."
            ),
            found_evidence=True,
            sources=[sources[0], sources[1]],
            method="test cross-report synthesis",
        )

    monkeypatch.setattr(research, "generate_cross_report_summary", fake_summary)
    response = client.post(
        "/research",
        json={
            "document_ids": [item["document_id"] for item in uploaded],
            "question": "Compare the risks mentioned by each report.",
        },
    )

    assert response.status_code == 200
    body = response.json()
    assert body["comparison_summary"] == body["answer"]
    assert body["found_evidence"] is True
    assert {
        (source["filename"], source["document_id"], source["page_number"])
        for source in body["sources"]
    } == {
        ("report-a.pdf", uploaded[0]["document_id"], 1),
        ("report-b.pdf", uploaded[1]["document_id"], 1),
    }


def test_question_without_matching_terms_says_no_evidence_was_found() -> None:
    pdf = make_text_pdf(["Revenue grew by 12 percent during the year."])
    upload = client.post(
        "/documents",
        files={"file": ("annual-report.pdf", pdf, "application/pdf")},
    )
    document_id = upload.json()["document_id"]

    answer = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "What was the lunar launch schedule?"},
    )

    assert answer.status_code == 200
    assert answer.json()["found_evidence"] is False
    assert answer.json()["sources"] == []


def test_hybrid_retrieval_unavailable_returns_service_unavailable(monkeypatch) -> None:
    pdf = make_text_pdf(["Revenue grew by 12 percent during the year."])
    upload = client.post(
        "/documents",
        files={"file": ("report.pdf", pdf, "application/pdf")},
    )
    document_id = upload.json()["document_id"]

    def unavailable(document, question, limit=15):
        raise RetrievalProviderError("Ollama embedding service unavailable")

    monkeypatch.setattr(research, "retrieve_sources", unavailable)

    response = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "What happened to revenue?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == "Ollama embedding service unavailable"


def test_rejects_non_pdf_file() -> None:
    response = client.post(
        "/documents",
        files={"file": ("report.txt", b"not a pdf", "text/plain")},
    )

    assert response.status_code == 415


def test_rejects_bad_pdf_signature() -> None:
    response = client.post(
        "/documents",
        files={"file": ("report.pdf", b"not a pdf", "application/pdf")},
    )

    assert response.status_code == 415


def test_question_for_unknown_document_returns_404() -> None:
    response = client.post(
        "/documents/not-a-real-id/questions",
        json={"question": "What was revenue?"},
    )

    assert response.status_code == 404


def test_unavailable_document_store_returns_service_unavailable(monkeypatch) -> None:
    def unavailable(_document_id):
        raise DocumentStoreUnavailableError(
            "The report database is unavailable; start PostgreSQL and retry."
        )

    monkeypatch.setattr(routes.document_store, "get", unavailable)
    response = client.post(
        "/documents/not-a-real-id/questions",
        json={"question": "What was revenue?"},
    )

    assert response.status_code == 503
    assert response.json()["detail"] == (
        "The report database is unavailable; start PostgreSQL and retry."
    )


def test_question_with_evidence_reports_missing_api_key(monkeypatch) -> None:
    monkeypatch.setenv("AI_PROVIDER", "openai")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    pdf = make_text_pdf(["Revenue increased by 12 percent."])
    upload = client.post(
        "/documents",
        files={"file": ("annual-report.pdf", pdf, "application/pdf")},
    )
    document_id = upload.json()["document_id"]

    answer = client.post(
        f"/documents/{document_id}/questions",
        json={"question": "How did revenue change?"},
    )

    assert answer.status_code == 503
    assert "OPENAI_API_KEY" in answer.json()["detail"]


def test_url_import_uses_the_upload_validation_and_persists_the_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    url = "https://example.org/report.pdf"
    metadata = {"url": url, "company_name": "Acme", "filing_type": "10-K", "fiscal_year": "2025"}
    contents = make_text_pdf(["Acme annual report for fiscal 2025"])

    async def fetch(requested: str, limit: int) -> tuple[bytes, str]:
        assert requested == url and limit == routes.document_store.max_upload_bytes
        return contents, "report.pdf"

    monkeypatch.setattr(routes, "fetch_report_pdf", fetch)
    response = client.post("/documents/from-url", json=metadata)
    assert response.status_code == 201
    saved = response.json()
    assert saved["source_url"] == url
    assert client.get(f"/documents/{saved['document_id']}/pdf").content == contents
    contents = make_text_pdf([" "])
    assert client.post("/documents/from-url", json=metadata).status_code == 422
    assert len(client.get("/documents").json()) == 1


@pytest.mark.parametrize(
    ("failure", "status"),
    [(AnswerGenerationError, 502), (ProviderUnavailableError, 503)],
)
def test_model_failures_keep_their_http_status(
    monkeypatch: pytest.MonkeyPatch, failure: type[AnswerGenerationError], status: int
) -> None:
    def fail(*args: object, **kwargs: object) -> AnswerResponse:
        raise failure("Model request failed.")

    monkeypatch.setattr(research, "generate_grounded_answer", fail)
    report = routes.document_store.add("example.pdf", [PageText(1, "Revenue rose by 10 percent.")])
    result = client.post(
        f"/documents/{report.document_id}/questions", json={"question": "How did revenue change?"}
    )
    assert result.status_code == status
    assert result.json() == {"detail": "Model request failed."}


def test_misconfigured_provider_is_reported_without_echoing_its_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AI_PROVIDER", "unsupported-secret-setting")
    report = routes.document_store.add("example.pdf", [PageText(1, "Revenue rose by 10 percent.")])
    result = client.post(
        f"/documents/{report.document_id}/questions", json={"question": "How did revenue change?"}
    )
    assert result.status_code == 500
    assert "AI_PROVIDER" in result.json()["detail"]
    assert "unsupported-secret-setting" not in result.text


def test_saved_report_reconciliation_links_to_uploaded_pdf() -> None:
    pdf = make_text_pdf(
        [
            "Consolidated Balance Sheets\n(in millions)\n2025 2024\nTotal assets $ 100 $ 99\nTotal liabilities $ 60 $ 55\nTotal equity $ 40 $ 44"
        ]
    )
    saved = client.post("/documents", files={"file": ("sample.pdf", pdf, "application/pdf")}).json()
    path = "/documents/" + saved["document_id"]
    response = client.get(path + "/reconciliations")
    assert response.status_code == 200
    balance = response.json()[0]
    assert balance["period"] == "2025"
    assert balance["outcome"] == "match"
    assert [c["page"] for c in balance["inputs"]] == [1, 1, 1]
    assert client.get(path + "/pdf").content == pdf
    assert client.get("/documents/missing/reconciliations").status_code == 404


def test_snapshot_replay_without_originals_or_model(monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = make_text_pdf(
        [
            "Consolidated Statements of Income\n(in millions)\n2025 2024\nTotal net sales $ 120 $ 100\nOperating income $ 10 $ 9"
        ]
    )
    ids = [
        client.post(
            "/documents", files={"file": (f"report{i}.pdf", pdf, "application/pdf")}
        ).json()["document_id"]
        for i in range(3)
    ]
    path = "/research/snapshots"
    for selection in (ids[:1], ids):
        response = client.post(
            path, json={"document_ids": selection, "question": "How has profitability changed?"}
        )
        assert response.status_code == 200
        record = response.json()
        assert len(record["filings"]) == len(selection)
        assert all(len(d["sha256"]) == 64 and d["checks"] for d in record["filings"])
        record["feedback"] = "Checked"
        restored = client.post(path + "/reopen", json=record).json()
        assert restored["verified_documents"] == selection
        assert restored["snapshot"] == record
        assert restored["replay"] and all("reproduced" in s for s in restored["replay"])
    client.delete("/documents/" + ids[0])
    monkeypatch.setenv("AI_PROVIDER", "invalid")
    record["result"]["reports"][0]["statement"]["trends"][0]["calculation"]["result_value"] = (
        "12345"
    )
    reopened = client.post(path + "/reopen", json=record).json()
    assert reopened["verified_documents"] == ids[1:]
    assert "discrepancy" in reopened["replay"][0]
    assert client.post(path + "/reopen", json={**record, "version": 2}).status_code == 422


def test_agent_snapshot_returns_verified_result_and_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    pdf = make_text_pdf(["Net sales increased during fiscal 2025."])
    document_id = client.post(
        "/documents", files={"file": ("agent-report.pdf", pdf, "application/pdf")}
    ).json()["document_id"]

    def fake_agent(context, tools):
        return AgentLoopResult(
            status="completed",
            final_answer="Net sales increased during fiscal 2025.",
            verified_answer=AnswerResponse(
                answer="Net sales increased during fiscal 2025.",
                found_evidence=True,
                sources=[
                    SourceExcerpt(page_number=1, excerpt="Net sales increased during fiscal 2025.")
                ],
                method="test verifier accepted exact quote",
            ),
            turns=2,
        )

    monkeypatch.setattr("app.services.research_agent.run_research_agent", fake_agent)
    response = client.post(
        "/research/snapshots",
        json={
            "document_ids": [document_id],
            "question": "How did net sales change?",
            "mode": "agent",
        },
    )
    assert response.status_code == 200
    snapshot = response.json()
    assert snapshot["mode"] == "agent"
    assert snapshot["result"]["answer"] == "Net sales increased during fiscal 2025."
    assert snapshot["result"]["status"] == "accepted"
    assert [step["stage"] for step in snapshot["result"]["trace"]] == ["retrieval", "verification"]
    assert "Agent turns: 2" in snapshot["steps"]


def test_agent_snapshot_rejects_multiple_reports() -> None:
    response = client.post(
        "/research/snapshots",
        json={
            "document_ids": ["report-a", "report-b"],
            "question": "Compare reports?",
            "mode": "agent",
        },
    )
    assert response.status_code == 422


def test_stream_reports_real_stages_and_one_result() -> None:
    import json

    pdf = make_text_pdf(
        [
            "Consolidated Statements of Income\n(in millions)\n2025 2024\nTotal net sales $ 120 $ 100\nOperating income $ 10 $ 9"
        ]
    )
    key = client.post("/documents", files={"file": ("sample.pdf", pdf, "application/pdf")}).json()[
        "document_id"
    ]
    payload = {"document_ids": [key], "question": "How has profitability changed?"}
    response = client.post("/research/snapshots/stream", json=payload)
    events = [json.loads(line) for line in response.iter_lines()]
    assert events[0]["stage"] == "Opening selected reports"
    assert all("stage" in event for event in events[:-1])
    assert events[-1]["record"]["filings"][0]["document_id"] == key
    payload["document_ids"] = [key, key]
    error = client.post("/research/snapshots/stream", json=payload)
    assert json.loads(error.text.splitlines()[-1]) == {"error": "Choose distinct reports."}
