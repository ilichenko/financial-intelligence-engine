"use strict";

const results = $("#results");
const waiting = $("#waiting");
const researchStatus = $("#research-status");
const workspace = $(".workspace");
let activeRun = null;

const slowWait = $("#long-wait");
const pauseMotion = $("#pause-motion");
const agentProgress = $("#agent-progress");
const agentStages = ["Scope selected report", "Retrieve page-linked evidence", "Draft answer from evidence", "Verify claims and citations"];
pauseMotion.onclick = () => {
  const paused = document.body.classList.toggle("motion-paused");
  pauseMotion.setAttribute("aria-pressed", String(paused));
  pauseMotion.textContent = paused ? "Resume animation" : "Pause animation";
};

// Loops stop when the research panel leaves view, including behind a dialog.
const searchVisibility = new IntersectionObserver(([entry]) => {
  waiting.classList.toggle("search-offscreen", !entry.isIntersecting);
});
searchVisibility.observe(waiting);

function clearResult() {
  if (activeRun) {
    activeRun.abort();
    activeRun = null;
  }
  slowWait.textContent = "";
  agentProgress.replaceChildren();
  agentProgress.hidden = true;
  $("#agent-progress-note").hidden = true;
  workspace.classList.remove("compact", "running");
  $("#follow-up").hidden = results.hidden = waiting.hidden = true;
  results.setAttribute("aria-busy", "false");
  results.replaceChildren();
  statusText(researchStatus);
  question.readOnly = false;
}

function renderEvidence(container, item) {
  const pages = new Map();
  for (const source of item.sources || []) {
    const page = source.page_number;
    if (!pages.has(page)) pages.set(page, new Set());
    if (source.excerpt) pages.get(page).add(source.excerpt);
  }
  if (!pages.size) return;
  const title = el("h4", `Source pages (${pages.size})`);
  const links = el("div", "", "pages");
  const passages = el("div", "", "passages");
  const entries = [...pages].sort(([a],[b]) => a - b);
  for (const [page, excerpts] of entries) {
    const pick = el("button", `p. ${page}`);
    pick.setAttribute("aria-expanded", "false");
    pick.onclick = () => {
      const wasOpen = pick.getAttribute("aria-expanded") === "true";
      for (const other of links.children) other.setAttribute("aria-expanded", "false");
      passages.replaceChildren();
      if (wasOpen) return;
      pick.setAttribute("aria-expanded", "true");
      passages.append(link(`Open original PDF at page ${page}`, pathFor(item) + "/pdf#page=" + page));
      for (const excerpt of excerpts) passages.append(el("blockquote", excerpt));
      if (!excerpts.size) passages.append(el("p", "No text excerpt was returned for this page."));
      revealContent(passages);
    };
    links.append(pick);
  }
  container.append(title, links, passages);
}

function renderCalculationDetails(container, trends) {
  const traced = trends.filter(trend => trend.calculation || trend.relative_calculation);
  if (!traced.length) return;

  const details = el("details", "", "calculation-details");
  details.append(el("summary", "How the changes were calculated"));
  for (const trend of traced) {
    const item = el("section", "", "calculation-item");
    item.append(el("h4", trend.metric));
    for (const calculation of [trend.calculation, trend.relative_calculation].filter(Boolean)) {
      const unit = calculation.result_unit.replaceAll("_", " ");
      const result = calculation.display_value || calculation.result_value;
      item.append(el("strong", `${calculation.formula} = ${result} ${unit}`));
      if (calculation.rounding) item.append(el("small", calculation.rounding));
      const inputs = el("ul", "", "calculation-inputs");
      for (const input of calculation.inputs) {
        const source = input.source;
        const entry = el("li");
        entry.append(el("span", `FY ${source.period_label}: ${input.raw_value} · PDF p. ${source.page_number}, table ${source.table_index}, row ${source.row_index} `));
        entry.append(link("Open source", `/documents/${encodeURIComponent(source.document_id)}/pdf#page=${source.page_number}`));
        inputs.append(entry);
      }
      item.append(inputs);
    }
    details.append(item);
  }
  container.append(details);
}

function renderStatement(container, statement) {
  const {trends, notes, explanation, explanation_verified} = statement;
  if (trends.length) {
    const {earlier_year, later_year} = trends[0];
    const rows = trends.map(row => [row.metric, row.earlier_value, row.later_value, row.change]);
    const figures = grid(["Metric", "FY " + earlier_year, "FY " + later_year, "Change"], rows);
    figures.classList.add("trends");
    for (const row of figures.querySelectorAll("tbody tr")) {
      for (const cell of row.querySelectorAll("td")) {
        cell.dataset.label = figures.querySelectorAll("thead th")[cell.cellIndex].textContent;
      }
    }
    container.append(figures);
    container.append(el("small", "Change is calculated. Percentages in parentheses are relative to the earlier value."));
    renderCalculationDetails(container, trends);
  }
  if (statement.claims?.length) {
    const checks = disclosure("Review individual claims");
    for (const claim of statement.claims) {
      checks.append(el("strong", claim.status.replaceAll("_", " ")), el("p", claim.text),
        el("small", claim.reason + (claim.pages.length ? " · PDF pages " + claim.pages.join(", ") : "")));
    }
    container.append(checks);
  }
  for (const note of notes) container.append(el("p", note, "note"));
  if (explanation) {
    container.append(el("h4", explanation_verified ? "Quote-verified explanation" : "Explanation not verified"),
      el("p", explanation, explanation_verified ? "answer" : "notice"));
  }
}

function renderReport(report, data) {
  const article = el("article", "", "finding");
  const heading = el("div", "", "row");
  const rejected = !report.found_evidence || data.status === "rejected";
  const limited = data.status === "partial" || data.trace?.some(step => step.decision === "partial")
    || (report.statement?.explanation && !report.statement.explanation_verified)
    || data.conflicts?.some(conflict => conflict.document_ids.includes(report.document_id));
  const verdict = rejected ? "Insufficient evidence" : limited ? "Partial evidence" : "Evidence found";
  heading.append(el("h3", identity(report)), el("span", verdict, rejected || limited ? "caution" : "supported"));
  article.append(heading);
  if (report.company_name) article.append(el("small", report.filename));
  if (report.statement) renderStatement(article, report.statement);
  else article.append(el("p", report.answer, "answer"));
  renderEvidence(article, report);
  results.append(article);
}

function renderResults(data, chosen, prompt, duration) {
  const heading = el("h2", prompt);
  heading.id = "results-heading";
  heading.tabIndex = -1;
  results.replaceChildren(heading);
  for (const conflict of data.conflicts || []) {
    const warning = el("div", "", "notice");
    warning.append(el("strong", `Conflicting ${conflict.metric} · ${identity(conflict)}`),
      el("p", `${conflict.values.join(" vs ")}. Check the original filings before combining these figures.`));
    results.append(warning);
  }
  const items = data.reports || [{...chosen[0], ...data}];
  if (data.reports && !items.some(item => item.statement)) {
    results.append(el("p", data.comparison_summary || data.answer, "answer"));
  }
  for (const blocker of data.comparison_blockers || []) {
    const notice = el("div", "", "notice");
    notice.append(
      el("strong", "Comparison not calculated"),
      el("p", `${blocker.filenames.join(" and ")}: ${blocker.message}`),
    );
    results.append(notice);
  }
  const differences = data.pairwise_differences?.length ? data.pairwise_differences : data.difference ? [data.difference] : [];
  if (differences.length) {
    const summary = disclosure(`Differences across reports (${differences.length})`);
    const rows = differences.map(diff => [
      diff.metric, diff.fiscal_year, diff.direction === "equal" ? "Equal" : diff.higher_filename || "—",
      `${diff.currency_symbol || ""}${diff.difference_value} ${diff.unit.replaceAll("_", " ")}`,
    ]);
    summary.append(grid(["Metric", "FY", "Higher report", "Difference"], rows));
    results.append(summary);
  }
  for (const item of items) renderReport(item, data);
  const trace = disclosure(`Research method and steps · ${duration}`);
  trace.id = "research-trace";
  trace.append(el("p", data.method));
  for (const step of data.trace || []) {
    const line = el("div", "", "step");
    const pages = step.evidence_pages?.length ? " · PDF pages " + step.evidence_pages.join(", ") : "";
    line.append(el("strong", step.stage.replaceAll("_", " ") + " · " + step.decision + pages), el("p", step.reason));
    trace.append(line);
  }
  if (data.run_id) trace.append(el("small", "Run ID " + data.run_id));
  results.append(trace);
  if (items.some(item => item.statement)) {
    const full = disclosure("Full written answer");
    full.append(el("p", data.answer, "answer"));
    results.append(full);
  }
  $("#research-form").hidden = true;
  $("#follow-up").hidden = results.hidden = false;
  results.setAttribute("aria-busy", "false");
  if (!main.inert && !$("dialog[open]")) {
    heading.focus({preventScroll:true});
    main.scrollIntoView({block:"start"});
  }
}

function clockText(start) {
  const seconds = Math.floor((performance.now() - start) / 1000);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

$("#research-form").onsubmit = async event => {
  event.preventDefault();
  const prompt = question.value.trim();
  if (activeRun || $("#ask-button").disabled || prompt.length < 3) return;
  const chosen = currentReports();
  const url = "/research/snapshots";
  const body = {
    document_ids:chosen.map(item => item.document_id),
    question:prompt,
    mode: $("#agent-mode").checked ? "agent" : "standard",
  };
  clearResult();
  const controller = new AbortController();
  activeRun = controller;
  const start = performance.now();
  if ($("#agent-mode").checked) {
    agentProgress.hidden = false;
    $("#agent-progress-note").hidden = false;
    agentProgress.replaceChildren(...agentStages.map((label, index) => {
      const item = el("li", label);
      item.dataset.stage = String(index);
      if (index === 0) item.classList.add("active");
      return item;
    }));
  }
  const timer = setInterval(() => {
    $("#elapsed").textContent = clockText(start);
    if (!agentProgress.hidden) {
      const active = Math.min(agentStages.length - 1, Math.floor((performance.now() - start) / 7000));
      all("li", agentProgress).forEach((item, index) => {
        item.classList.toggle("active", index === active);
        item.classList.toggle("pending", index > active);
      });
    }
    if (!slowWait.textContent && performance.now() - start >= 20000) {
      slowWait.textContent = "Still working. Larger reports and local models can take longer. You can stop waiting and keep your question.";
    }
  }, 1000);
  controller.signal.addEventListener("abort", () => clearInterval(timer), {once:true});
  $("#elapsed").textContent = "0:00";
  $("#working-scope").textContent = chosen.map(identity).join("  /  ");
  workspace.classList.add("compact", "running");
  waiting.hidden = false;
  results.setAttribute("aria-busy", "true");
  question.readOnly = true;
  updateScope();
  statusText(researchStatus, "Research in progress.");
  main.scrollIntoView({block:"start"});
  try {
    const data = await request(url, {...jsonBody(body), signal:controller.signal});
    if (activeRun !== controller) return;
    showSnapshot(data, clockText(start));
    statusText(researchStatus, "Research complete. Review the answer and its evidence.");
  } catch (error) {
    if (activeRun !== controller) return;
    statusText(researchStatus, error.message + " Your question is saved here. Try again.", true);
  } finally {
    clearInterval(timer);
    if (activeRun === controller) {
      activeRun = null;
      slowWait.textContent = "";
      waiting.hidden = true;
      results.setAttribute("aria-busy", "false");
      workspace.classList.remove("running");
      question.readOnly = false;
      updateScope();
    }
  }
};

for (const action of all("#follow-up button")) {
  action.onclick = () => {
    clearResult();
    if (action.id === "new") question.value = "";
    updateScope();
    question.focus();
  };
}

$("#stop").onclick = () => {
  clearResult();
  updateScope();
  statusText(researchStatus, "Stopped waiting. The server may still finish this request.");
  question.focus();
};
question.oninput = updateScope;
question.onkeydown = event => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    $("#research-form").requestSubmit();
  }
};
for (const suggestion of all("#suggestions button")) {
  suggestion.onclick = () => {
    question.value = suggestion.textContent;
    updateScope();
    question.focus();
  };
}
loadLibrary();

function showSnapshot(record, duration, verified, replay = []) {
  renderResults(record.result, record.filings, record.question, duration);
  const review = disclosure("Research record and statement checks");
  review.append(el("p", new Date(record.created).toLocaleString()),
    el("p", Object.values(record.settings).join(" · ")));
  for (const step of record.steps) review.append(el("p", step));
  for (const filing of record.filings) {
    review.append(el("h4", filing.filename));
    const hash = el("small", "SHA-256 " + (filing.sha256 || "unavailable"));
    hash.style.overflowWrap = "anywhere";
    review.append(hash);
    for (const check of filing.checks) {
      const row = disclosure(check.period + " · " + check.formula + " · " + check.outcome.replaceAll("_", " "));
      row.append(el("p", check.reason || "Difference " + check.difference + " · Tolerance ±" + check.tolerance));
      for (const cell of check.inputs) {
        row.append(el("p", cell.label + " " + cell.raw + " " + (cell.unit || "") + " · PDF p. " + cell.page + ", table " + cell.table + ", row " + cell.row));
      }
      review.append(row);
    }
  }
  for (const message of replay) review.append(el("p", message));
  if (verified) {
    const ids = new Set(verified);
    for (const a of results.querySelectorAll("a")) {
      if (!verified.some(id => a.pathname === "/documents/" + encodeURIComponent(id) + "/pdf")) a.replaceWith(el("small", "Original unavailable or changed"));
    }
    results.prepend(el("p", "Imported record · Matching original PDFs " + ids.size + "/" + record.filings.length + ". File contents are user supplied.", "notice"));
  }
  const feedback = el("textarea");
  feedback.maxLength = 2000;
  feedback.placeholder = "Review notes for the saved copy";
  feedback.setAttribute("aria-label", "Review notes");
  feedback.value = record.feedback;
  review.append(feedback);
  const save = el("button", "Download research JSON", "plain");
  save.onclick = () => {
    const json = JSON.stringify({...record,feedback:feedback.value}, null, 2);
    const url = URL.createObjectURL(new Blob([json], {type:"application/json"}));
    const a = document.createElement("a");
    a.href = url;
    a.download = "research-" + record.id + ".json";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  };
  results.append(review, save);
}

$("#open-run").onclick = () => $("#run-file").click();
$("#run-file").onchange = async event => {
  const file = event.target.files[0];
  if (!file) return;
  event.target.value = "";
  try {
    const raw = JSON.parse(await file.text());
    const data = await request("/research/snapshots/reopen", jsonBody(raw));
    clearResult();
    question.value = data.snapshot.question;
    showSnapshot(data.snapshot, "saved run", data.verified_documents, data.replay);
  } catch (error) {
    statusText($("#library-status"), "Could not open research. " + error.message, true);
  }
};
