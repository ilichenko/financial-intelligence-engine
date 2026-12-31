# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Users

Financial researchers need a clear path from selecting an annual report to checking the evidence behind an answer.

## Product Purpose

Help a user ask questions about uploaded financial reports and review the supporting report pages. Success means the user can understand an answer, see where it came from, and recognize when the available evidence is insufficient.

## Positioning

The prototype retrieves evidence within each uploaded report and returns page-level citations; comparison mode keeps each report's answer and sources attributable to that report.

## Operating Context

The initial research scope is annual financial reports. The user uploads one text-based PDF to ask about it, or two to five PDFs to compare them. The app suggests company name, filing type, and fiscal year from the report's first four pages; the user confirms or corrects the labels, asks a question, then reviews the answer and cited excerpts against the original PDF.

## Capabilities and Constraints

- The web interface supports single-report questions and comparisons across two to five reports.
- The API extracts selectable PDF text and supported financial tables, retrieves relevant evidence, and can return page-cited answers.
- Answers may use an extractive path, a configured local model, or a configured OpenAI API provider.
- Numeric checks and source membership checks help validate answers but cannot guarantee correctness; users should check cited pages in the original PDF.
- With PostgreSQL configured, report metadata, extracted pages, and uploaded PDFs persist across restarts. Without it, reports remain in memory only. HTTP Basic authentication protects the local interface and API; it is a single-user local barrier, not a production identity system.
- Annual filings can be found through the SEC company-ticker and submissions data. The user opens the SEC source, saves the filing as a PDF, and uploads it; automatic conversion of filing HTML is not supported. Direct PDF links can also be imported. Scanned PDFs requiring OCR are not supported.
- Quarterly reports and earnings releases can be uploaded, but annual reports are the validated focus; quarterly table layouts have not been qualified.
- The user wants a better user experience. No more specific workflow change has been defined, so the current API-supported tasks remain the scope of this redesign.
- Research routing is deterministic and limited to the supported workflows (single-report evidence answers, risk questions, profitability analysis, and report comparisons); there is no general-purpose autonomous agent.

## Evidence on Hand

- Current app and API: `app/static/index.html`, `app/api/routes.py`, and `app/schemas/answers.py`.
- Product constraints and setup: `README.md`.
- No customer testimonials, performance guarantees, or product brand assets are established. Do not invent them.

## Product Principles

- Keep report identity and evidence visible wherever an answer is read.
- Make the next action clear for both first-time and returning users.
- Preserve uncertainty: show when evidence is missing or conflicts are detected.
- Communicate evidence and product limitations without interrupting the research task.
