"use strict";

const results = $("#results");
const waiting = $("#waiting");
const researchStatus = $("#research-status");
const workspace = $(".workspace");
let activeRun = null;

const slowWait = $("#long-wait");
const pauseMotion = $("#pause-motion");
const agentProgress = $("#agent-progress");
function activity(stage) {
  const prior = agentProgress.lastElementChild;
  prior?.classList.remove("active");
  const row = el("li", stage, "active");
  row.setAttribute("aria-current", "step");
  prior?.removeAttribute("aria-current");
  agentProgress.append(row);
  agentProgress.hidden = false;

}

async function streamResearch(body, controller, url = "/research/snapshots/stream", onStage = activity) {
  const response = await fetch(url, {...jsonBody(body), signal:controller.signal});
  if (!response.ok) throw requestError(response.status, await response.json().catch(() => null));
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const {value, done} = await reader.read();
    if (done) throw new Error("The connection closed before a result arrived.");
    if (controller.signal.aborted) throw controller.signal.reason;
    const lines = (buffer + value).split("\n");
    buffer = lines.pop();
    for (const line of lines) {
      const event = JSON.parse(line);
      if (event.error) throw new Error(event.error);
      if (event.record) return event.record;
      if (event.stage) onStage(event.stage);
    }
  }
}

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
  delete results.dataset.view;
  $("#follow-up .plain")?.remove();
  workspace.scrollTop = 0;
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
      const groups = new Map();
      for (const excerpt of excerpts) {
        const parsed = /^(parsed|matching parsed|reconstructed|document metadata)/i.test(excerpt);
        const label = parsed ? "Extracted financial data" : "Retrieved passages";
        if (!groups.has(label)) {
          const group = el("section", "", "evidence-group");
          group.append(el("small", label));
          groups.set(label, group);
          passages.append(group);
        }
        const group = groups.get(label);
        const row = excerpt.match(/^Parsed statement row \(table (\d+), row (\d+)\): (.+?); fiscal (\d{4}): (.+?); unit context: (.+)$/i);
        if (row) {
          const [, table, index, metric, year, value, units] = row;
          const detail = disclosure(metric + " · FY " + year + " · " + value);
          detail.append(el("small", units + " · Table " + table + ", row " + index), el("p", excerpt));
          group.append(detail);
        } else {
          group.append(el(parsed ? "p" : "blockquote", excerpt));
        }
      }
      if (!excerpts.size) passages.append(el("p", "No text excerpt was returned for this page."));
      revealContent(passages);
    };
    links.append(pick);
  }
  container.append(title, links, passages);
  links.firstElementChild.click();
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
    const magnitudes = trends.map(trend => {
      const calc = trend.relative_calculation;
      return calc?.result_unit === "%" ? Math.abs(Number(calc.result_value.replaceAll(",", ""))) : NaN;
    });
    const largest = Math.max(0, ...magnitudes.filter(Number.isFinite));
    if (largest > 0) {
      all("tbody tr", figures).forEach((row, i) => {
        if (!Number.isFinite(magnitudes[i])) return;
        const bar = el("span", "", "movement");
        bar.setAttribute("aria-hidden", "true");
        bar.style.setProperty("--amount", (100 * magnitudes[i] / largest) + "%");
        row.lastElementChild.append(bar);
      });
    }
    container.append(figures);
    if (largest > 0) container.append(el("small", "Bars compare the size of relative changes within this report. Direction is shown by the sign."));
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
  const checks = disclosure("Statement checks");
  for (const note of notes) {
    const line = el("p", note, "note");
    if (/· .+: match$/i.test(note)) checks.append(line);
    else container.append(line);
  }
  if (checks.childElementCount > 1) container.append(checks);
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
  if (report.statement) {
    const {explanation, explanation_verified, trends} = report.statement;
    if (explanation && !explanation_verified) article.append(el("p", "Cause not verified. The figures alone do not explain why they changed.", "notice"));
    if (trends.length) article.append(el("h4", "Reported figures & calculated changes"));
    renderStatement(article, report.statement);
  }
  else {
    article.append(el("h4", rejected ? "Evidence limit" : "Research response"));
    article.append(el("p", report.answer, "answer"));
    if (report.method || data.method) article.append(el("small", "Method · " + (report.method || data.method)));
  }
  if (rejected) article.append(el("p", "Try specifying a fiscal year or selecting another filing.", "notice"));
  if (report.sources?.length) {
    const inspect = el("button", "Inspect cited passages →");
    inspect.onclick = () => {
      $(".brief-nav").children[1].click();
      $(".brief-nav").children[1].focus();
    };
    article.append(inspect);
  }
  results.append(article);
}

function renderResults(data, chosen, prompt, duration) {
  $("#cover").hidden = $("#start").hidden = $("#research-form").hidden = true;
  const heading = el("h2", prompt);
  heading.id = "results-heading";
  heading.tabIndex = -1;
  results.replaceChildren(heading);
  const reportsUsed = data.reports || [data];
  const pages = reportsUsed.reduce((n, report) => n + new Set((report.sources || []).map(s => s.page_number)).size, 0);
  results.append(el("small", chosen.length + (chosen.length === 1 ? " report" : " reports") + " · " + pages + (pages === 1 ? " cited page" : " cited pages") + " · " + duration));
  const navigation = el("nav", "", "brief-nav");
  navigation.setAttribute("aria-label", "View research");
  results.append(navigation);
  for (const conflict of data.conflicts || []) {
    const warning = el("div", "", "notice");
    warning.append(el("strong", `Conflicting ${conflict.metric} · ${identity(conflict)}`),
      el("p", `${conflict.values.join(" vs ")}. Check the original filings before combining these figures.`));
    results.append(warning);
  }
  const items = data.reports || [{...chosen[0], ...data}];
  if (items.length > 1 && !items.some(item => item.statement)) {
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
  const trace = disclosure("Research method and steps");
  trace.id = "research-trace";
  trace.append(el("p", data.method));
  const timeline = el("ol", "", "trace-timeline");
  for (const step of data.trace || []) {
    const line = el("li");
    line.dataset.decision = step.decision;
    const pages = [...new Set(step.evidence_pages || [])].sort((a,b) => a-b);
    line.append(el("strong", step.stage.replaceAll("_", " ") + " · " + step.decision), el("p", step.reason));
    if (pages.length) line.append(el("small", "PDF " + (pages.length === 1 ? "page " : "pages ") + pages.join(", "), "trace-pages"));
    timeline.append(line);
  }
  trace.append(timeline);
  if (data.run_id) trace.append(el("small", "Run ID " + data.run_id));
  results.append(trace);
  const evidence = el("section", "", "evidence-inspector");
  evidence.setAttribute("aria-label", "Source evidence");
  for (const item of items) {
    evidence.append(el("h3", identity(item)));
    if (item.sources?.length) renderEvidence(evidence, item);
    else evidence.append(el("p","No cited pages. Try a more specific question or choose another report."));
  }
  results.append(evidence);
  for (const [label, target] of [["Answer", "answer"], ["Evidence", "source"], ["Audit trail", "audit"]]) {
    const tab = el("button", label);
    tab.onclick = () => {
      for (const child of all("button",navigation)) child.setAttribute("aria-pressed", String(child === tab));
      results.dataset.view = target;
      for (const child of results.children) {
        if (child === heading || child === heading.nextElementSibling || child === navigation) continue;
        const group = child === evidence ? "source" : child === trace || child.classList.contains("audit") ? "audit" : "answer";
        child.hidden = group !== target && !(child === evidence && target === "answer");
      }
      trace.open = target === "audit";
      revealContent(results);
    };
    navigation.append(tab);
  }
  navigation.firstElementChild.click();
  if (items.some(item => item.statement)) {
    const full = disclosure("Full written answer");
    full.append(el("p", data.answer, "answer"));
    results.append(full);
  }
  $("#overview").hidden = true;
  $("#follow-up").hidden = results.hidden = false;
  results.setAttribute("aria-busy", "false");
  if (!main.inert && !$("dialog[open]")) {
    heading.focus({preventScroll:true});
    workspace.scrollTop = 0;
    workspace.scrollIntoView({block:"start"});
  }
}

function clockText(start) {
  const seconds = Math.floor((performance.now() - start) / 1000);
  return `${Math.floor(seconds / 60)}:${String(seconds % 60).padStart(2, "0")}`;
}

function showReview(data, report) {
  if (!data.pending && data.outcome === "approved" && data.answer_result) {
    const answer = data.answer_result;
    renderResults({...answer, reports:[{...report, ...answer}]}, [report], data.question, "reviewed");

    if (data.supervisor_history?.length) {
      const plan = disclosure("Supervisor decisions");
      const steps = el("ol", "", "supervisor-steps");
      for (const step of data.supervisor_history) {
        const row = el("li");
        row.append(el("strong", step.next_agent),
          el("small", step.fallback ? "Python fallback" : "Workflow decision"),
          el("p", step.objective));
        steps.append(row);
      }
      plan.append(steps);
      plan.classList.add("audit");
      plan.hidden = true;
      results.append(plan);
    }
    statusText(researchStatus, "Approval saved. Review the research result and its sources.");
    return;
  }
  const heading = el("h2", data.pending ? "Evidence review required" : `Review ${data.outcome}`);
  heading.id = "results-heading";
  heading.tabIndex = -1;
  delete results.dataset.view;
  results.replaceChildren(heading, el("p", data.question || ""));
  workspace.scrollTop = 0;
  $("#desk-state").textContent = data.pending ? "Review" : "Reviewed";
  if (!data.pending) {
    const message = data.outcome === "approved" ? "Your approval was saved." :
      data.outcome === "rejected" ? "Your rejection was saved." :
      "Your decision was saved. Some evidence remains unresolved.";
    results.append(el("p", message, "review-confirmation"));
    if (data.answer_error) results.append(el("p", data.answer_error, "notice"));
    if (data.review_decision?.reason) {
      results.append(el("p", `Reason: ${data.review_decision.reason}`));
    }
    const evidence = disclosure(`Reviewed evidence (${(data.sources || []).length})`);
    for (const source of data.sources || []) {
      const link = el("a", `Open PDF · page ${source.page_number}`);
      link.href = `${pathFor(report)}/pdf#page=${source.page_number}`;
      link.target = "_blank";
      link.rel = "noopener";
      evidence.append(link, el("p", source.excerpt));
    }
    results.append(evidence);
    $("#overview").hidden = true;
    $("#follow-up").hidden = results.hidden = false;
    statusText(researchStatus, message);
    heading.focus({preventScroll:true});
    heading.scrollIntoView({block:"start"});
    return;
  }
  const groups = new Map();
  for (const source of data.sources || []) {
    if (!groups.has(source.page_number)) groups.set(source.page_number, new Set());
    groups.get(source.page_number).add(source.excerpt);
  }
  const decision = el("div", "", "decision");
  const reason = el("input");
  reason.maxLength = 1000;
  reason.required = true;
  reason.placeholder = "Brief reason (required)";
  reason.setAttribute("aria-label", "Decision reason (required)");
  decision.append(reason);
  if (data.requires_review) results.append(el("p", "Unresolved evidence remains. Approval does not verify unsupported claims.", "notice"));
  results.append(el("small", identity(report) + " · Approve to continue with this evidence, or reject to end the review."), decision);
  for (const [page, excerpts] of [...groups].sort(([a],[b]) => a-b)) {
    const group = disclosure("PDF page " + page + " · " + excerpts.size + (excerpts.size === 1 ? " passage" : " passages"));
    group.open = page === Math.min(...groups.keys());
    group.append(link("Open original page ↗", pathFor(report) + "/pdf#page=" + page));
    for (const text of excerpts) group.append(el("blockquote", text));
    results.append(group);
  }
  if (!groups.size) results.append(el("p","No passages returned. Reject or try another question."));
  {
    for (const approved of [true, false]) {
      const button = el("button", approved ? "Approve" : "Reject", approved ? "primary" : "secondary");
      button.onclick = async () => {
        if (!reason.value.trim()) { reason.value = ""; reason.reportValidity(); return; }
        const buttons = all("button", results);
        buttons.forEach(item => item.disabled = true);
        const progress = el("div", approved ? "Saving approval and preparing the research result…" : "Saving rejection…", "notice");
        progress.setAttribute("role", "status");
        decision.append(progress);
        reason.disabled = true;
        library.inert = true;
        $("#follow-up").inert = true;
        $("header").inert = true;
        try {
          const stages = el("ol", "", "review-progress");
          progress.append(stages);
          const updated = await streamResearch(
            {approved, reason:reason.value.trim()}, new AbortController(),
            `/research/reviews/${encodeURIComponent(data.thread_id)}/decision/stream`,
            stage => {
              stages.lastElementChild?.removeAttribute("aria-current");
              const entry = el("li", stage);
              entry.setAttribute("aria-current", "step");
              stages.append(entry);
            },
          );
          showReview(updated, report);
          $("#desk-state").textContent = "Reviewed";
        } catch (error) {
          statusText(researchStatus, error.message, true);
          progress.remove();
          const recover = el("button", "Check saved review", "secondary");
          decision.append(recover);
          recover.onclick = async () => {
            recover.disabled = true;
            try {
              const saved = await request(`/research/reviews/${encodeURIComponent(data.thread_id)}`);
              if (!saved.pending || !saved.review_decision) {
                showReview(saved, report);
                const restoredReason = results.querySelector(".decision input");
                if (restoredReason) restoredReason.value = reason.value;
              } else {
                statusText(researchStatus, "Research is still pending. Check the saved review again shortly.");
              }
            } catch (recoveryError) {
              statusText(researchStatus, recoveryError.message, true);
            } finally {
              recover.disabled = false;
            }
          };
        } finally {
          library.inert = false;
          $("#follow-up").inert = false;
          $("header").inert = false;
        }
      };
      button.disabled = approved && !groups.size;
      decision.append(button);
    }
  }
  $("#overview").hidden = true;
  $("#follow-up").hidden = results.hidden = false;
  workspace.scrollIntoView({block:"start"});
}

$("#research-form").onsubmit = async event => {
  event.preventDefault();
  const prompt = question.value.trim();
  if (activeRun || $("#ask-button").disabled || prompt.length < 3) return;
  const chosen = currentReports();
  const reviewFirst = $("#request-review").checked;
  clearResult();
  const body = {
    document_ids:chosen.map(item => item.document_id),
    question:prompt,
    mode: !comparing() && $("#agent-mode").checked ? "agent" : "standard",
  };
  const controller = new AbortController();
  activeRun = controller;
  const start = performance.now();
  $("#agent-progress-note").hidden = reviewFirst;
  $("#waiting-heading").textContent = reviewFirst ? "Evidence review" : "Analyzing your question";
  $("#working-scope").nextElementSibling.textContent = reviewFirst ? "This workflow returns the evidence together." : "";
  if (reviewFirst) activity("Preparing evidence for your review");
  else activity("Sending your question");
  const timer = setTimeout(() => {
    slowWait.textContent = "Still working. You can stop waiting and keep your question.";
  }, 20000);
  controller.signal.addEventListener("abort", () => clearTimeout(timer), {once:true});
  $("#working-scope").textContent = chosen.map(identity).join("  /  ") + " · " + prompt;
  workspace.classList.add("compact", "running");
  workspace.scrollTop = 0;
  waiting.hidden = false;
  results.setAttribute("aria-busy", "true");
  question.readOnly = true;
  updateScope();
  statusText(researchStatus, "Research in progress.");
  workspace.scrollIntoView({block:"start"});
  try {
    if (reviewFirst) {
      const review = await streamResearch({document_id:chosen[0].document_id, question:prompt}, controller, "/research/reviews/stream");
      if (activeRun !== controller) return;
      showReview(review, chosen[0]);
      statusText(researchStatus, "Evidence ready for review.");
      return;
    }
    const data = await streamResearch(body, controller);
    if (activeRun !== controller) return;
    showSnapshot(data, clockText(start));
    workspace.scrollTop = 0;
    statusText(researchStatus, "Research complete. Review the answer and its evidence.");
  } catch (error) {
    if (activeRun !== controller) return;
    statusText(researchStatus, error.message + " Your question is saved here. Try again.", true);
  } finally {
    clearTimeout(timer);
    if (activeRun === controller) {
      if (results.hidden) workspace.classList.remove("compact");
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
    if (action.id === "new") question.focus();
    else { $("#pick").focus({preventScroll:true}); window.scrollTo(0,0); }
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
    $("#more-questions").open = false;
    question.value = suggestion.textContent.trim();
    updateScope();
    question.focus();
  };
}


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
    results.insertBefore(el("p", "Imported record · Matching original PDFs " + ids.size + "/" + record.filings.length + ". File contents are user supplied.", "notice"), results.querySelector(".brief-nav").nextElementSibling);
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
  review.classList.add("audit");
  review.hidden = true;
  results.append(review);
  $("#follow-up").append(save);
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
    $("#overview").hidden = true;
    workspace.classList.add("compact");
    $("#desk-state").textContent = "Saved run";
    question.value = data.snapshot.question;
    showSnapshot(data.snapshot, "saved run", data.verified_documents, data.replay);
  } catch (error) {
    statusText($("#library-status"), "Could not open research. " + error.message, true);
  }
};
