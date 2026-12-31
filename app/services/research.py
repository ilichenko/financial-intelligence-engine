"""Coordinate single-report and multi-report research independently of HTTP."""

import os
import re
from itertools import combinations
from uuid import uuid4

from pydantic import BaseModel

from app.schemas.answers import (
    AnswerResponse,
    ClaimDecision,
    ResearchReportAnswer,
    ResearchResponse,
    SourceExcerpt,
)
from app.schemas.research_workflow import (
    ResearchAnswerResponse,
    ResearchContext,
    VerificationStatus,
    WorkflowDecision,
    WorkflowTraceEntry,
)
from app.services.answer_generator import (
    AnswerGenerationError,
    MissingApiKeyError,
    ProviderUnavailableError,
    UnsupportedProviderError,
    generate_cross_report_summary,
    generate_grounded_answer,
)
from app.services.claims import check_driver, verify_changes
from app.services.comparison import (
    ComparisonDecision,
    compare_report_values,
    find_same_company_conflicts,
    format_difference_summary,
)
from app.services.document_store import Document
from app.services.financial_fact_extraction import extract_structured_financial_facts
from app.services.management_discussion import (
    direct_driver_quotes,
    driver_failure_reason,
    management_discussion_pages,
)
from app.services.metric_matching import (
    is_risk_question,
    metric_matches_question,
    risk_retrieval_query,
)
from app.services.profitability_research import (
    is_cost_increase_question,
    research_profitability,
)
from app.services.progress import announce
from app.services.question_answering import RetrievalProviderError, retrieve_sources
from app.services.research_planner import plan_research
from app.services.research_workflow import log_research_trace, run_report_research
from app.services.risk_evidence import risk_factor_pages, verbatim_risk_quotes


def risk_sources(document: Document, question: str, limit: int = 7) -> list[SourceExcerpt]:
    """Prefer retrieved passages in the filing’s risk-factor section."""
    sources = retrieve_sources(document, risk_retrieval_query(question), limit=limit)
    risk_pages = risk_factor_pages(document)
    section_sources = [source for source in sources if source.page_number in risk_pages]
    return section_sources or sources


def answer_for_document(
    document: Document,
    question: str,
    source_limit: int = 15,
    retrieval_query: str | None = None,
    allowed_pages: set[int] | None = None,
) -> ResearchAnswerResponse:
    """Retrieve and answer within one report so page numbers cannot collide."""
    original_sources: list[SourceExcerpt] = []

    def retrieve_evidence() -> list[SourceExcerpt]:
        retrieval_limit = (
            max(source_limit, len(document.pages)) if allowed_pages is not None else source_limit
        )
        if retrieval_query is None and is_risk_question(question):
            found = risk_sources(document, question, min(retrieval_limit, 3))
        else:
            announce("Searching for relevant passages")
            found = retrieve_sources(document, retrieval_query or question, limit=retrieval_limit)
        if allowed_pages is not None:
            found = [source for source in found if source.page_number in allowed_pages]
            found = found[:source_limit]
        original_sources.extend(found)
        return found

    verification_status: VerificationStatus = "rejected"
    workflow = None
    try:
        announce("Researching the question against report passages")
        workflow = run_report_research(
            document,
            ResearchContext(question=question, document_ids=[document.document_id]),
            retrieve_evidence=retrieve_evidence,
            answer_question=lambda prompt, sources, tables: generate_grounded_answer(
                prompt, sources, financial_tables=tables
            ),
        )
        response = workflow.response
        verification_status = workflow.status
    except AnswerGenerationError:
        if not is_risk_question(question):
            raise
        response = AnswerResponse(
            answer="The model could not produce a verified answer.",
            found_evidence=False,
            sources=original_sources,
            method="model generation failed; checking for verbatim risk evidence",
        )
    if verification_status == "rejected" and is_risk_question(question):
        quotes = verbatim_risk_quotes(document, question, original_sources)
        if quotes:
            response = response.model_copy(
                update={
                    "answer": "The report states:\n\n"
                    + "\n\n".join(f"“{source.excerpt}”" for source in quotes),
                    "found_evidence": True,
                    "sources": quotes,
                    "method": response.method + "; verbatim risk statements shown",
                }
            )
    response_sources = (
        [
            source.model_copy(
                update={"document_id": document.document_id, "filename": document.filename}
            )
            for source in response.sources
        ]
        if "; verbatim risk statements shown" in response.method
        else [
            next(
                original.model_copy(
                    update={"document_id": document.document_id, "filename": document.filename}
                )
                for original in original_sources
                if original.page_number == source.page_number
            )
            for source in response.sources
        ]
    )
    return ResearchAnswerResponse(
        **response.model_dump(exclude={"financial_facts", "sources"}),
        financial_facts=response.financial_facts,
        status=verification_status,
        run_id=workflow.run_id if workflow else None,
        trace=workflow.trace if workflow else [],
        sources=response_sources,
    )


class DriverEvidence(BaseModel):
    """Retrieved management discussion for later comparison with financial findings."""

    pages: list[int]
    evidence: AnswerResponse | None = None
    retrieval_failed: bool = False


def collect_driver_evidence(document: Document, question: str | None) -> DriverEvidence:
    """Search management discussion independently of financial calculations."""
    retrieval_failed = False
    announce("Locating management commentary")
    md_and_a_pages = management_discussion_pages(document)
    if question and is_cost_increase_question(question):
        driver_question = (
            "In the MD&A results discussion, find the report's explanation, if any, for "
            "the largest increasing expense line items identified in the financial "
            "statement. Ignore Risk Factors and hypothetical statements. Return at most "
            "two complete sentences copied verbatim from the source, with no paraphrase "
            "or added claims. Set claim_evidence.claim and quote to the exact same source "
            "sentence. Cite the source page. If no sentence directly explains an actual "
            "change, abstain."
        )
        retrieval_query = (
            "research and development sales and marketing general and administrative "
            "amortization restructuring expenses increased primarily due to partially offset by"
        )
    else:
        driver_question = (
            "In the MD&A results discussion, find the report's explanation, if any, for the "
            "latest year-over-year movement in gross margin, cost of sales, or operating "
            "expenses. Ignore Risk Factors and hypothetical statements. Return at most two "
            "complete sentences copied verbatim from the source, with no paraphrase or added "
            "claims. For each answer sentence, set claim_evidence.claim to that exact sentence "
            "and quote to the same exact sentence. Cite the source page. If no sentence directly "
            "explains an actual change, abstain."
        )
        retrieval_query = (
            "gross margin increased decreased primarily due to partially offset by "
            "product mix tariff higher costs operating expenses"
        )
    try:
        evidence = (
            answer_for_document(
                document,
                driver_question,
                source_limit=7,
                retrieval_query=retrieval_query,
                allowed_pages=md_and_a_pages,
            )
            if md_and_a_pages
            else None
        )
    except RetrievalProviderError:
        retrieval_failed = True
        evidence = None
    except (
        MissingApiKeyError,
        ProviderUnavailableError,
        AnswerGenerationError,
        UnsupportedProviderError,
    ):
        evidence = None

    return DriverEvidence(
        pages=sorted(md_and_a_pages), evidence=evidence, retrieval_failed=retrieval_failed
    )


def add_profitability_driver_analysis(
    result: ResearchResponse,
    documents: list[Document],
    question: str | None = None,
    prepared_evidence: dict[str, DriverEvidence] | None = None,
) -> ResearchResponse:
    """Add report-specific driver explanations only from verified source claims."""
    provider = os.getenv("AI_PROVIDER", "extractive").strip().lower()
    reports = {report.document_id: report for report in result.reports}
    sources_by_key = {
        (source.document_id, source.page_number, source.excerpt): source
        for source in result.sources
    }
    explanations = []
    verified_explanation_found = False
    verbatim_quotes_found = False
    extracted_passages_found = False

    for document in documents:
        report = reports.get(document.document_id)
        if report is None:
            continue
        review = report.statement
        if review is not None:
            verify_changes(document, review)
            for claim in review.claims:
                if claim.status == "unsupported":
                    report.answer = report.answer.replace(claim.text, claim.reason)
                    result.answer = result.answer.replace(claim.text, claim.reason)
            review.trends = [
                t for t, c in zip(review.trends, review.claims) if c.status == "supported"
            ]
        prepared = (prepared_evidence or {}).get(document.document_id)
        if prepared is None:
            prepared = collect_driver_evidence(document, question)
        retrieval_failed = prepared.retrieval_failed
        md_and_a_pages = set(prepared.pages)
        evidence = prepared.evidence

        direct_quotes: list[SourceExcerpt] = []
        if not md_and_a_pages:
            explanation = "No driver claim was accepted because the report's Item 7 MD&A section could not be located."
        elif evidence is None:
            explanation = "Driver review could not run with the current retrieval or model service."
        elif provider == "extractive" and evidence.found_evidence:
            extracted_passages_found = True
            explanation = (
                "Potentially relevant passages were retrieved, but extractive mode does not "
                "synthesize or verify a causal explanation. Review the cited passages below."
            )
            for source in evidence.sources:
                sources_by_key[(document.document_id, source.page_number, source.excerpt)] = source
        elif evidence.found_evidence:
            explanation = evidence.answer
            if review is not None:
                candidates = [
                    check_driver(t, document, review, evidence.sources)
                    for t in re.split(r"(?<=[.!?])\s+|\n+", evidence.answer)
                    if t.strip()
                ]
                review.claims.extend(candidates)
                explanation = (
                    " ".join(c.text for c in candidates if c.status == "supported")
                    or "No explanation passed the period and cause checks."
                )
                review.explanation_verified = any(c.status == "supported" for c in candidates)
                verified_explanation_found |= review.explanation_verified
            else:
                verified_explanation_found = True
            for source in evidence.sources:
                sources_by_key[(document.document_id, source.page_number, source.excerpt)] = source
        else:
            explanation = driver_failure_reason(evidence)
            direct_quotes = direct_driver_quotes(document, evidence.sources)
            if direct_quotes:
                verbatim_quotes_found = True
                explanation = (
                    "The model draft failed quote verification; the following are verbatim "
                    "report sentences, shown as source text rather than a model conclusion."
                )
                for source in direct_quotes:
                    sources_by_key[(document.document_id, source.page_number, source.excerpt)] = (
                        source
                    )
            elif evidence.sources:
                explanation += " Candidate pages are linked below for manual review; their driver claims remain unverified."
                for source in evidence.sources:
                    sources_by_key[(document.document_id, source.page_number, source.excerpt)] = (
                        source
                    )

        if review is not None:
            if retrieval_failed:
                explanation = "Retrieval failed while searching for the cause."
            if not any(c.kind == "driver" for c in review.claims):
                decision = ClaimDecision(
                    kind="driver",
                    text="Explanation of the change",
                    status="unavailable",
                    reason=explanation,
                )
                if retrieval_failed:
                    decision.status = "retrieval_failed"
                elif evidence is not None:
                    decision.pages = sorted({s.page_number for s in evidence.sources})
                    decision.status = "source_only" if decision.pages else "no_evidence"
                    for source in evidence.sources:
                        for sentence in re.split(r"(?<=[.!?])\s+", source.excerpt):
                            if "disclos" in sentence.lower():
                                disclosure = check_driver(sentence, document, review, [source])
                                if disclosure.status == "not_disclosed":
                                    decision = disclosure
                                    explanation = disclosure.reason
                review.claims.append(decision)
            review.explanation = explanation
        report.answer = f"{report.answer}\nReport-stated drivers: {explanation}"
        report.found_evidence = report.found_evidence or bool(
            evidence is not None
            and (
                review.explanation_verified if review else evidence.found_evidence or direct_quotes
            )
        )
        report.sources = [
            source
            for (document_id, _, _), source in sources_by_key.items()
            if document_id == document.document_id
        ]
        explanations.append(f"{document.company_name or document.filename}: {explanation}")

    summary = (
        result.answer
        + "\n\n4. Retrieved report explanations for potential profitability drivers; model-written "
        "claims are included only when their cited quotes pass verification.\n"
        + "\n".join(explanations)
    )
    driver_method = (
        "quote-verified driver claims"
        if verified_explanation_found
        else "verbatim source driver sentences; model draft rejected"
        if verbatim_quotes_found
        else "potential driver passages only"
        if extracted_passages_found
        else "no driver explanation verified"
    )
    return result.model_copy(
        update={
            "answer": summary,
            "comparison_summary": summary,
            "sources": list(sources_by_key.values()),
            "reports": list(reports.values()),
            "found_evidence": result.found_evidence
            or verified_explanation_found
            or verbatim_quotes_found,
            "method": result.method + "; " + driver_method,
        }
    )


def _cross_report_narrative_answer(documents: list[Document], question: str) -> ResearchResponse:
    """Synthesize report-tagged evidence with collision-free internal pages."""
    model_sources: list[SourceExcerpt] = []
    original_sources: dict[int, SourceExcerpt] = {}
    for report_index, document in enumerate(documents, start=1):
        retrieved = (
            risk_sources(document, question, 5)
            if is_risk_question(question)
            else retrieve_sources(document, question)[:5]
        )
        for source in retrieved:
            internal_page = report_index * 1000 + source.page_number
            model_sources.append(
                SourceExcerpt(
                    page_number=internal_page,
                    excerpt=(
                        f"Company: {document.company_name or 'unspecified'}; "
                        f"filing: {document.filing_type or 'unspecified'}; "
                        f"fiscal year: {document.fiscal_year or 'unspecified'}; "
                        f"filename: {document.filename}\n{source.excerpt}"
                    ),
                )
            )
            original_sources[internal_page] = source.model_copy(
                update={
                    "document_id": document.document_id,
                    "filename": document.filename,
                }
            )

    abstention = "The reports do not provide enough shared evidence to compare this topic."
    if any(
        not any(source.document_id == document.document_id for source in original_sources.values())
        for document in documents
    ):
        return ResearchResponse(
            answer=abstention,
            found_evidence=False,
            sources=[],
            method="cross-report synthesis; one report had no retrieved evidence",
            reports=[
                ResearchReportAnswer(
                    document_id=document.document_id,
                    filename=document.filename,
                    company_name=document.company_name,
                    filing_type=document.filing_type,
                    fiscal_year=document.fiscal_year,
                    answer="No matching evidence was retrieved from this report.",
                    found_evidence=False,
                    sources=[],
                    method="BM25 retrieval",
                )
                for document in documents
            ],
        )

    announce("Drafting a comparison from retrieved passages")
    summary = generate_cross_report_summary(question, model_sources)
    mapped_sources = [
        original_sources[source.page_number]
        for source in summary.sources
        if source.page_number in original_sources
    ]
    cited_document_ids = {source.document_id for source in mapped_sources}
    if not summary.found_evidence or not all(
        document.document_id in cited_document_ids for document in documents
    ):
        return ResearchResponse(
            answer=abstention,
            found_evidence=False,
            sources=[],
            method="cross-report synthesis; citations did not cover both reports",
            reports=[
                ResearchReportAnswer(
                    document_id=document.document_id,
                    filename=document.filename,
                    company_name=document.company_name,
                    filing_type=document.filing_type,
                    fiscal_year=document.fiscal_year,
                    answer="No cross-report claim was verified for this report.",
                    found_evidence=False,
                    sources=[],
                    method=summary.method,
                )
                for document in documents
            ],
        )

    report_results = []
    for document in documents:
        cited_sources = [
            source for source in mapped_sources if source.document_id == document.document_id
        ]
        report_results.append(
            ResearchReportAnswer(
                document_id=document.document_id,
                filename=document.filename,
                company_name=document.company_name,
                filing_type=document.filing_type,
                fiscal_year=document.fiscal_year,
                answer="Evidence from this report is included in the comparison summary.",
                found_evidence=bool(cited_sources),
                sources=cited_sources,
                method=summary.method,
            )
        )
    return ResearchResponse(
        answer=summary.answer,
        found_evidence=True,
        sources=mapped_sources,
        method=summary.method,
        reports=report_results,
        comparison_summary=summary.answer,
    )


def research_document(document: Document, question: str) -> ResearchAnswerResponse:
    """Choose one report workflow and return its evidence and verification trace."""
    business = _business_description(document, question)
    if business is not None:
        return business
    latest_metric = _latest_reported_metric(document, question)
    if latest_metric is not None:
        return latest_metric
    plan = plan_research(
        question,
        report_count=1,
        provider=os.getenv("AI_PROVIDER", "extractive").strip().lower(),
    )
    if plan == "profitability":
        run_id = uuid4().hex[:12]
        announce("Comparing fiscal periods and statement values")
        financial_result = research_profitability([document], question)
        base_report = financial_result.reports[0].model_copy()
        workflow = add_profitability_driver_analysis(financial_result, [document], question)
        return profitability_answer(document, financial_result, workflow, base_report, run_id)
    return answer_for_document(document, question)


def profitability_answer(
    document: Document,
    financial_result: ResearchResponse,
    workflow: ResearchResponse,
    base_report: ResearchReportAnswer,
    run_id: str,
) -> ResearchAnswerResponse:
    """Combine financial and narrative findings into the report response."""
    final_report = workflow.reports[0]
    trace = [
        WorkflowTraceEntry(
            stage="financial_analysis",
            decision="continue" if base_report.found_evidence else "stop",
            evidence_pages=list(
                dict.fromkeys(source.page_number for source in base_report.sources)
            ),
            reason=(
                "Parsed statement values were available for the profitability analysis."
                if base_report.found_evidence
                else "No supported statement values were extracted."
            ),
        )
    ]
    financial_source_keys = {
        (source.page_number, source.excerpt) for source in financial_result.sources
    }
    driver_sources = [
        source
        for source in workflow.sources
        if (source.page_number, source.excerpt) not in financial_source_keys
    ]
    driver_outcome = workflow.method.rsplit("; ", 1)[-1]
    trace.append(
        WorkflowTraceEntry(
            stage="driver_research",
            decision="accept" if "quote-verified" in driver_outcome else "partial",
            evidence_pages=list(dict.fromkeys(source.page_number for source in driver_sources)),
            reason=driver_outcome,
        )
    )
    conflicts = [
        conflict
        for conflict in financial_result.conflicts
        if document.document_id in conflict.document_ids
    ]
    status: VerificationStatus = (
        "rejected"
        if not final_report.found_evidence
        else "partial"
        if conflicts
        or not base_report.found_evidence
        or (
            final_report.statement
            and any(c.status != "supported" for c in final_report.statement.claims)
        )
        else "accepted"
    )
    decisions_by_status: dict[VerificationStatus, WorkflowDecision] = {
        "accepted": "accept",
        "partial": "partial",
        "rejected": "reject",
    }
    verification_decision = decisions_by_status[status]
    trace.append(
        WorkflowTraceEntry(
            stage="verification",
            decision=verification_decision,
            evidence_pages=list(
                dict.fromkeys(source.page_number for source in final_report.sources)
            ),
            reason=workflow.method,
        )
    )
    log_research_trace(run_id, document.document_id, trace)
    return ResearchAnswerResponse(
        answer=workflow.answer,
        statement=final_report.statement,
        conflicts=conflicts,
        found_evidence=workflow.found_evidence,
        sources=workflow.sources,
        method=workflow.method,
        status=status,
        run_id=run_id,
        trace=trace,
    )


def _business_description(document: Document, question: str) -> ResearchAnswerResponse | None:
    """Quote an explicit business overview when the report provides one."""
    if "main business" not in question.casefold():
        return None
    for page in document.pages:
        match = re.search(
            r"(?:^|\n)(?:Company Background|Business Overview|Our Business)\s*\n\s*([^.!?\n]+(?:\n(?!\s*\n)[^.!?\n]+)*[.!?])",
            page.text,
            re.IGNORECASE,
        )
        if not match:
            continue
        quote = " ".join(match.group(1).split())
        if len(quote) > 700 or len(quote.split()) < 6:
            continue
        source = SourceExcerpt(
            document_id=document.document_id,
            filename=document.filename,
            page_number=page.page_number,
            excerpt=quote,
        )
        return ResearchAnswerResponse(
            answer=f"The report describes the business as follows: “{quote}”",
            found_evidence=True,
            sources=[source],
            method="verbatim business overview from report",
            status="accepted",
            trace=[
                WorkflowTraceEntry(
                    stage="verification",
                    decision="accept",
                    evidence_pages=[page.page_number],
                    reason="Quoted the business overview directly from the report.",
                )
            ],
        )
    return None


def _latest_reported_metric(document: Document, question: str) -> ResearchAnswerResponse | None:
    """Answer an unambiguous latest-year amount from positioned statement cells."""
    if (
        "latest reported fiscal year" not in question.casefold()
        or not question.casefold().startswith("what were ")
    ):
        return None
    facts = [
        fact
        for fact in extract_structured_financial_facts(document)
        if fact.value_type == "amount"
        and re.fullmatch(r"(?:19|20)\d{2}", fact.period_label)
        and fact.unit_context
        and metric_matches_question(question, fact.reported_label)
    ]
    if not facts or len({fact.metric for fact in facts}) != 1:
        return None
    year = max(fact.period_label for fact in facts)
    latest = [fact for fact in facts if fact.period_label == year]
    values = {re.sub(r"[\s,$€£¥]", "", fact.raw_value) for fact in latest}
    scales = {
        match.group(1).casefold()
        for fact in latest
        if (
            match := re.search(
                r"\bin\s+(millions?|thousands?|billions?)\b", fact.unit_context or "", re.I
            )
        )
    }
    if len(values) != 1 or len(scales) != 1:
        return None
    fact = latest[0]
    sources = [
        SourceExcerpt(
            document_id=document.document_id,
            filename=document.filename,
            page_number=item.page_number,
            excerpt=f"Matching parsed table row: {item.reported_label}; {year}: {item.raw_value}; unit context: {item.unit_context}",
        )
        for item in latest
    ]
    return ResearchAnswerResponse(
        answer=f"{fact.reported_label} was {fact.raw_value} in fiscal {year} ({fact.unit_context}).",
        found_evidence=True,
        sources=sources,
        method="positioned financial statement cells; latest reported fiscal year",
        status="accepted",
        trace=[
            WorkflowTraceEntry(
                stage="verification",
                decision="accept",
                evidence_pages=sorted({s.page_number for s in sources}),
                reason="Matched the requested metric, fiscal year and consistent table units.",
            )
        ],
    )


def research_reports(documents: list[Document], question: str) -> ResearchResponse:
    """Choose a multi-report workflow and retain evidence for each filing."""
    plan = plan_research(
        question,
        report_count=len(documents),
        provider=os.getenv("AI_PROVIDER", "extractive").strip().lower(),
    )
    if plan == "profitability":
        return add_profitability_driver_analysis(
            research_profitability(documents, question),
            documents,
            question,
        )
    if plan == "cross_report_narrative":
        return _cross_report_narrative_answer(documents, question)

    parts = []
    sources: list[SourceExcerpt] = []
    methods = []
    per_report_answers: list[tuple[Document, AnswerResponse]] = []
    report_results: list[ResearchReportAnswer] = []
    for document in documents:
        result = answer_for_document(document, question)
        if result.found_evidence:
            parts.append(f"{document.filename}: {result.answer}")
            sources.extend(result.sources)
            report_answer = result.answer
            report_sources = result.sources
        else:
            parts.append(
                f"{document.filename}: No supported answer was found in this report; "
                "no cross-report difference was calculated."
            )
            report_answer = "No supported answer was found in this report."
            report_sources = []
        report_results.append(
            ResearchReportAnswer(
                document_id=document.document_id,
                filename=document.filename,
                company_name=document.company_name,
                filing_type=document.filing_type,
                fiscal_year=document.fiscal_year,
                answer=report_answer,
                found_evidence=result.found_evidence,
                sources=report_sources,
                method=result.method,
            )
        )
        methods.append(result.method)
        per_report_answers.append((document, result))

    announce("Checking for contradictory figures")
    conflicts = find_same_company_conflicts(per_report_answers)
    pairwise_differences = []
    comparison_blockers = []
    for (first_document, first_answer), (second_document, second_answer) in combinations(
        per_report_answers, 2
    ):
        same_company_conflict = any(
            first_document.document_id in conflict.document_ids
            or second_document.document_id in conflict.document_ids
            for conflict in conflicts
        )
        decision = (
            ComparisonDecision(reason="conflicting_filings")
            if same_company_conflict
            else compare_report_values(
                question,
                first_document.document_id,
                first_document.filename,
                first_answer,
                second_document.document_id,
                second_document.filename,
                second_answer,
            )
        )
        if decision.difference:
            pairwise_differences.append(decision.difference)
        elif blocker := decision.blocker(
            first_document.document_id,
            first_document.filename,
            second_document.document_id,
            second_document.filename,
        ):
            comparison_blockers.append(blocker)
    difference = pairwise_differences[0] if len(pairwise_differences) == 1 else None
    if difference:
        parts.append(format_difference_summary(difference))
    elif pairwise_differences:
        parts.append("Pairwise numeric differences are available in the structured response.")

    if conflicts:
        parts.append(
            "Conflicting values were found across filings for the same company and period; "
            "review the cited reports before relying on a combined result."
        )

    summary = "\n".join(parts)
    return ResearchResponse(
        answer=summary,
        found_evidence=all(result.found_evidence for _, result in per_report_answers),
        sources=sources,
        method=f"{len(documents)}-report comparison; " + "; ".join(dict.fromkeys(methods)),
        reports=report_results,
        difference=difference,
        pairwise_differences=pairwise_differences,
        comparison_blockers=comparison_blockers,
        comparison_summary=summary,
        conflicts=conflicts,
    )
