---
name: Financial Intelligence Engine
description: A searchable report library and a reading pane for questions, financial comparisons and cited evidence.
colors:
  ink: "#19213b"
  muted: "#58647c"
  line: "#dfe4ef"
  rail: "#f4f6fc"
  surface: "#ffffff"
  soft: "#e6ecff"
  blue: "#3453db"
  fold: "#7455dc"
  deep: "#243eb6"
  selected: "#e1e9ff"
  scope: "#eef2ff"
  ok: "#116349"
  ok-bg: "#e5f6ef"
  warn: "#875008"
  warn-bg: "#fff4db"
  danger: "#ac3037"
  focus: "#405dea"
typography:
  display:
    fontFamily: "Manrope, system-ui, sans-serif"
    fontSize: "clamp(34px, 3.55vw, 52px)"
    fontWeight: 740
    lineHeight: 1.32
    letterSpacing: "-0.04em"
  body:
    fontFamily: "Manrope, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 500
    lineHeight: 1.55
  answer:
    fontFamily: "system-ui, sans-serif"
    fontSize: "16px"
    fontWeight: 400
    lineHeight: 1.7
rounded:
  status: "7px"
  input: "8px"
  button: "9px"
  report: "10px"
  drop: "15px"
  composer: "18px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "20px"
  xl: "28px"
  section: "32px"
components:
  button-primary:
    backgroundColor: "{colors.blue}"
    textColor: "{colors.surface}"
    rounded: "{rounded.button}"
    padding: "10px 18px"
  button-secondary:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.button}"
    padding: "7px 12px"
  input:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.input}"
    padding: "11px 12px"
  report-selected:
    backgroundColor: "{colors.selected}"
    textColor: "{colors.deep}"
    rounded: "{rounded.report}"
    padding: "13px 3px 13px 11px"
  composer:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.ink}"
    rounded: "{rounded.composer}"
    padding: "19px"
  evidence:
    backgroundColor: "{colors.ok-bg}"
    textColor: "{colors.ok}"
    rounded: "{rounded.status}"
    padding: "4px 9px"
  caution:
    backgroundColor: "{colors.warn-bg}"
    textColor: "{colors.warn}"
    rounded: "{rounded.status}"
    padding: "4px 9px"
  page:
    backgroundColor: "{colors.surface}"
    textColor: "{colors.deep}"
    rounded: "{rounded.button}"
    padding: "5px 11px"
---

# Design System: Financial Intelligence Engine

## Overview

**Creative North Star: "From question to source page"**

A pale periwinkle library keeps filings in reach while a white reading pane gives the question and its evidence room. The selected company and fiscal period follow the question into each finding.

The folded F combines a curved spine with a smaller page fold. Use the SVG master in the library, above the question and as the favicon. Keep the two shapes distinct at 16 px and allow at least one fold width of space around the standalone symbol in the workspace.

A small document-and-magnifier graphic scans while the engine works. When results arrive, the question becomes the heading and the interface makes room for figures, qualifications and direct links to the original PDFs.

**Key Characteristics:**

- A searchable report library with a dedicated details action for each filing.
- A central question field with a visible report selection and suggested questions.
- Side-by-side fiscal periods, explicit evidence limits and source pages grouped by report.

## Colors

**The State Rule.** Use blue for actions and selection, green for evidence found, amber for qualifications and conflicts, and red for errors and deletion. State the outcome in words.

Use navy text and muted blue-gray metadata against the white reading pane or the periwinkle library. Give the selected report a pale blue fill. Use the darker indigo for text links, scope controls and page references.

## Typography

Use locally served Manrope for the interface. The opening question uses a fluid size from 34 to 52px. The submitted question uses 23 to 31px. Set the report title at 18px, financial tables at 14px and metadata at 12 to 13px. Keep tabular numerals in tables and timers. Use the system sans-serif at 16px with 1.7 line height for long answers and 15px for quoted passages.

## Layout

On wider screens, the sticky library occupies 22vw within a 280 to 330px range. Library rows scroll independently. The 73px header holds the library toggle, research mode and help. Center the initial question in a column up to 708px wide. Give pending research and results up to 860px.

At 800px and below, the library becomes a drawer. Stack each trend's change below the two year values. Keep wide source tables horizontally scrollable. At 540px and below, let the company occupy a full row above filing type and fiscal year.

## Elevation & Depth

Use a thin divider between the library and reading pane. Reserve soft shadows for the question field, raised mode selection and focused dialogs. Separate findings with rules. Use a dark translucent scrim behind modal content.

## Shapes

Use 9px corners on buttons, 10px on selected report rows and 18px on the initial question field and dialogs. A dashed, rounded outline identifies the file drop area. Use matching line icons for document actions.

## Components

- **Report library.** Select one report with a radio control or two to five with checkboxes. Keep label edits, PDF access, extracted tables and deletion in the report details dialog.
- **Add reports.** Offer file upload, SEC discovery and direct PDF links. Show progress and errors per file. Keep failed files available for retry.
- **Question field.** Show the selected report or count next to Ask. Suggestions fill the field for review. Keep the question available after an error.
- **Waiting.** Show elapsed time, selected filings, available provider settings and Stop waiting. A stopped browser request may still finish on the server.
- **Findings.** Show conflicts before comparisons. Pair each financial table with notes and an explicit explanation status. Group distinct passages under one control per physical page within each filing. Keep method details, the returned trace and the full written analysis available through disclosures.

**The Progress Rule.** Show a percentage only when the browser can measure transferred bytes. Use an indeterminate sweep while the server reads a PDF. Research has one scanning graphic and no percentage.

The two logo curves settle over 580ms with an 85ms offset. Allow 340ms for the mode switch, 360–380ms for the library and 320ms for dialogs to open. During pending research, move the magnifier over a small path in a 2.8-second cycle. Pause loops in background tabs, behind a dialog and when the research panel leaves view. Offer a manual animation pause. Upload processing retains its 1.6-second indeterminate sweep. Results enter once over 350ms. Each selected citation passage enters over 180ms; cancel a previous reveal when the page changes. Disable all motion, including programmatic reveals and the dialog backdrop, when reduced motion is requested. Show a static graphic and textual status instead.

Show a long-wait explanation once after 20 seconds, without claiming server stages. Keep the timer outside live regions. Preserve dialog or drawer focus when results arrive. Newly saved reports receive a 320ms highlight in the library. Upload rows expose queued, uploading, processing and error states through text and color. The queue removes saved files without an artificial completion delay.

## Do's and Don'ts

### Do

- Do keep the company, period and filename near their supporting evidence.
- Do distinguish reported figures from calculated changes and label unverified explanations.
- Do keep the status text and elapsed time readable with motion disabled.

### Don't

- Don't invent a completion percentage or a live research stage.
- Don't combine citations from different filings because the page numbers match.
- Don't use color alone to imply that rising costs or falling revenue are good or bad.


## Light and dark themes

Apply `data-theme="light"` or `data-theme="dark"` to the root element. Load
`app/static/theme.js` before the stylesheet so a saved theme is applied before
first paint. Initially follow `prefers-color-scheme`; a manual header toggle
persists `fie-theme` in localStorage. Follow system changes until the user picks
a theme. Synchronize other tabs through the storage event. Storage failures
must leave a working session toggle. Avoid broad animated color transitions.

Dark surfaces use a navy canvas (`#101522`), a library (`#151b2a`) and a raised
surface (`#1b2233`). Main text is `#edf0f9`; muted text is `#a9b3ca`. Primary
buttons use `#425bd2` with white text, while links and graphics use lighter
indigo. Use semantic variables for inputs, dialogs, tables, selections, source
passages, success, warnings and errors. Keep the existing folded F artwork.

## Suggested questions

Offer eight questions covering profitability, rising costs, risks, net sales,
assets, liabilities, R&D and the main business. Show the first four, then a
native More questions disclosure for the remaining four. Adapt all eight
prompts to single-report or comparison scope. Selection fills the question
field so the user can edit it before submitting. Prompts are entry points to
existing workflows, and cannot guarantee that every report has the evidence.
