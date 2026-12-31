"use strict";

const $ = selector => document.querySelector(selector);
const all = (selector, root = document) => [...root.querySelectorAll(selector)];
const reports = [];
const selected = new Set();
const library = $("#library");
const main = $("#research");
const details = $("#report-details");
const filter = $("#filter");
const question = $("#question");

const reducedMotion = matchMedia("(prefers-reduced-motion: reduce)");

const lessMotion = $("#less-motion");
lessMotion.onchange = () => {
  document.body.classList.toggle("static-view", lessMotion.checked);
  if (lessMotion.checked) document.getAnimations().forEach(animation => animation.cancel());
};

function revealContent(node) {
  node.getAnimations().forEach(animation => animation.cancel());
  if (lessMotion.checked || reducedMotion.matches || document.hidden) return;
  node.animate([
    { opacity: .5, transform: "translateY(4px)" },
    { opacity: 1, transform: "translateY(0)" },
  ], { duration: 180, easing: "cubic-bezier(.22,1,.36,1)" });
}

reducedMotion.addEventListener("change", () => {
  if (reducedMotion.matches) document.getAnimations().forEach(animation => animation.cancel());
});
function updateVisibility() {
  document.body.classList.toggle("background-tab", document.hidden);
}
document.addEventListener("visibilitychange", updateVisibility);
updateVisibility();
const comparing = () => $("#compare-mode").checked;
const currentReports = () => reports.filter(report => selected.has(report.document_id));
const nameOf = report => report.company_name || report.filename;
const period = report => report.fiscal_year ? `FY ${report.fiscal_year}` : "";
const identity = report => [nameOf(report), period(report)].filter(Boolean).join(" · ");
const pathFor = report => "/documents/" + encodeURIComponent(report.document_id);

function el(tag, text = "", className = "") {
  const node = document.createElement(tag);
  node.className = className;
  node.textContent = text;
  return node;
}

function icon(name) {
  const ns = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(ns, "svg");
  const use = document.createElementNS(ns, "use");
  svg.setAttribute("class", "ico");
  svg.setAttribute("aria-hidden", "true");
  use.setAttribute("href", "#i-" + name);
  svg.append(use);
  return svg;
}

function button(label, glyph, action, className = "icon-only") {
  const node = el("button", "", className);
  node.type = "button";
  node.title = label;
  node.setAttribute("aria-label", label);
  node.append(icon(glyph));
  node.onclick = action;
  return node;
}

function link(label, url) {
  const anchor = el("a", label);
  const target = new URL(url, location.href);
  if (target.origin === location.origin || target.protocol === "https:") {
    anchor.href = target.href;
    anchor.target = "_blank";
    anchor.rel = "noopener noreferrer";
  }
  return anchor;
}

function statusText(node, message = "", error = false) {
  node.textContent = message;
  node.classList.toggle("error", error);
}

function requestError(code, body) {
  const detail = body?.detail;
  if (typeof detail === "string") return new Error(detail);
  if (Array.isArray(detail)) return new Error(detail.map(item => item.msg).join(". "));
  return new Error(`The request failed (${code}). Try again or check the server.`);
}

async function request(url, options = {}) {
  const response = await fetch(url, options);
  if (response.status === 204) return null;
  const body = await response.json().catch(() => null);
  if (!response.ok || body === null) throw requestError(response.status, body);
  return body;
}

function jsonBody(body, method = "POST") {
  return {method, headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)};
}

function grid(headers, rows) {
  const wrapper = el("div", "", "grid");
  const table = el("table");
  const header = table.createTHead().insertRow();
  for (const title of headers) {
    const cell = el("th", title);
    cell.scope = "col";
    header.append(cell);
  }
  const body = table.createTBody();
  for (const [label, ...values] of rows) {
    const row = body.insertRow();
    const cell = el("th", label);
    cell.scope = "row";
    row.append(cell);
    for (const value of values) row.insertCell().textContent = value ?? "—";
  }
  wrapper.append(table);
  return wrapper;
}

function disclosure(title) {
  const node = el("details");
  node.append(el("summary", title));
  return node;
}

function metadataFields(container, report = {}, required = true) {
  for (const [key, title, limit] of [
    ["company_name", "Company", 160], ["filing_type", "Filing type", 80], ["fiscal_year", "Fiscal year", 4],
  ]) {
    const suggestion = report.metadata_suggestions?.[key];
    const label = el("label", title);
    const input = el("input");
    input.required = required;
    input.maxLength = limit;
    input.name = key;
    input.value = report[key] || suggestion?.value || "";
    if (key === "fiscal_year") {
      input.inputMode = "numeric";
      input.pattern = "(19|20)[0-9]{2}";
      input.placeholder = "YYYY";
    }
    label.append(input);
    if (!report.metadata_confirmed && suggestion) label.append(el("small", `Suggested · p. ${suggestion.page_number}`));
    container.append(label);
  }
}

function renderLibrary() {
  const list = $("#uploaded-reports");
  const term = filter.value.trim().toLowerCase();
  list.replaceChildren();
  $("#report-count").textContent = reports.length;
  filter.disabled = $("#search-toggle").disabled = !reports.length;
  for (const report of reports) {
    const id = report.document_id;
    if (![identity(report), report.filename, report.filing_type].join(" ").toLowerCase().includes(term)) continue;
    const row = el("div", "", "report");
    const label = el("label");
    const input = el("input");
    input.type = comparing() ? "checkbox" : "radio";
    input.name = "report-selection";
    input.checked = selected.has(id);
    input.value = id;
    input.setAttribute("aria-label", `Use ${identity(report)}, ${report.filename}`);
    input.onchange = () => {
      if (!comparing()) selected.clear();
      if (input.checked && selected.size === 5) {
        input.checked = false;
        statusText($("#library-status"), "Choose up to five reports.", true);
        return;
      }
      if (input.checked) selected.add(id);
      else selected.delete(id);
      statusText($("#library-status"));
      if (!comparing()) $("#filings").hidePopover();
      clearResult();
      updateScope();

    };
    const info = el("span", "", "report-info");
    info.title = report.filename;
    const meta = [period(report), report.filing_type, `${report.page_count} pages`].filter(Boolean);
    info.append(el("strong", nameOf(report)), el("small", meta.join(" · ")));
    label.append(input, icon("file"), info);
    const more = button(`Report details for ${identity(report)}`, "more", () => inspect(report));
    if (!report.metadata_confirmed && Object.values(report.metadata_suggestions || {}).some(Boolean)) {
      more.classList.add("review");
      more.title = "Review suggested report labels";
    }
    row.append(label, more);
    list.append(row);
  }
  if (!list.childElementCount) list.append(el("p", reports.length ? "No matching reports." : "Your saved reports will appear here."));
  updateScope();
}

function updateScope() {
  const chosen = currentReports();
  const valid = comparing() ? chosen.length >= 2 && chosen.length <= 5 : chosen.length === 1;
  $("#picked").textContent = comparing() ? chosen.length + " selected" : chosen.length ? identity(chosen[0]) : "";
  $("#pick").disabled = !!activeRun;
  $("#cover").hidden = !reports.length || !!activeRun || !results.hidden;
  $("#research-form").hidden = !reports.length || !!activeRun || !results.hidden;
  $("#start").hidden = !!reports.length || !results.hidden;
  $("#method").hidden = comparing();
  const agent = !comparing() && $("#agent-mode").checked;
  $("#mode-help").textContent = comparing() ? "Select two to five filings to compare." : agent ? "Agent · One report" : "One report";
  $("#overview").hidden = !reports.length || !!activeRun || !results.hidden;
  if (!$("#overview").hidden) showOverview(chosen);
  for (const control of all(".modes input, .report input, .report button, #suggestions button, [data-add], #open-run")) control.disabled = !!activeRun;
  $("#request-review").disabled = comparing() || agent || !!activeRun;
  if (comparing() || agent) $("#request-review").checked = false;
  $(".review-option").hidden = comparing() || agent;
  $("#desk-state").textContent = !reports.length ? "No reports" : activeRun ? "Researching" : !results.hidden ? (results.querySelector("input[aria-label]") ? "Review" : "Research record") : valid ? "Ready" : "Select reports";

  question.placeholder = comparing() ? "Ask about the selected reports…" : "Ask a question about this report…";
  $("#scope-note").textContent = !reports.length ? "" : !valid
    ? (comparing() ? "Select two to five reports from the library." : "Select a report from the library.")
    : "";
  $("#ask-button").disabled = !valid || question.value.trim().length < 3 || !!activeRun;
  all("#suggestions button").forEach(button => {
    button.querySelector(".suggestion-text").textContent = comparing()
      ? button.dataset.compare : button.dataset.single;
  });
}

function addReport(report) {
  reports.unshift(report);
  filter.value = "";
  if (!comparing()) selected.clear();
  if (selected.size < 5) selected.add(report.document_id);
  clearResult();
  renderLibrary();
  const added = all("#uploaded-reports input").find(input => input.value === report.document_id);
  if (added) added.closest(".report").classList.add("report-added");
}

function inspect(report) {
  const heading = el("div", "", "row");
  const title = el("h2", identity(report));
  title.id = "detail-title";
  heading.append(title, button("Close", "x", () => details.close()));
  const pdf = link("Open original PDF", pathFor(report) + "/pdf");
  details.replaceChildren(heading, el("p", report.filename), pdf);
  const form = el("form");
  const fields = el("div", "", "fields");
  metadataFields(fields, report);
  const save = el("button", "Save labels", "primary");
  const feedback = el("div");
  feedback.setAttribute("role", "status");
  form.append(el("h3", report.metadata_confirmed ? "Report labels" : "Review report labels"), fields, save, feedback);
  form.onsubmit = async event => {
    event.preventDefault();
    save.disabled = true;
    try {
      const updated = await request(pathFor(report) + "/metadata", jsonBody(Object.fromEntries(new FormData(form)), "PATCH"));
      Object.assign(report, updated);
      clearResult();
      renderLibrary();
      title.textContent = identity(report);
      statusText(feedback, "Labels saved.");
      form.querySelectorAll("small").forEach(note => note.remove());
    } catch (error) {
      statusText(feedback, error.message, true);
    } finally { save.disabled = false; }
  };
  const tables = disclosure("Extracted financial tables");
  const content = el("div");
  tables.append(content);
  tables.ontoggle = async () => {
    if (!tables.open || tables.dataset.loaded) return;
    tables.dataset.loaded = "loading";
    content.textContent = "Reading tables…";
    try {
      const data = await request(pathFor(report) + "/financial-tables");
      content.textContent = data.tables.length ? "" : "No supported multi-year tables were recognized.";
      for (const table of data.tables) {
        const rows = table.rows.map(row => [row.metric, ...table.years.map(year =>
          [row.values_by_year[year], row.percentages_by_year?.[year]].filter(Boolean).join(" · ") || "—")]);
        content.append(el("p", [`PDF page ${table.page_number}`, table.unit_context].filter(Boolean).join(" · ")), grid(["Metric", ...table.years], rows));
      }
      tables.dataset.loaded = "true";
    } catch (error) {
      content.textContent = error.message;
      delete tables.dataset.loaded;
    }
  };
  const remove = el("button", "Delete report", "danger");
  remove.onclick = async () => {
    if (!confirm(`Permanently delete ${report.filename}, its extracted text and stored PDF?`)) return;
    remove.disabled = true;
    try {
      await request(pathFor(report), {method:"DELETE"});
      reports.splice(reports.indexOf(report), 1);
      selected.delete(report.document_id);
      if (!comparing() && !selected.size && reports.length) selected.add(reports[0].document_id);
      clearResult();
      renderLibrary();
      details.close();
      statusText($("#library-status"), "Report deleted.");
    } catch (error) {
      statusText(feedback, error.message, true);
      remove.disabled = false;
    }
  };
  const checks = disclosure("Reconcile financial statements");
  const results = el("div");
  checks.append(results);
  checks.ontoggle = async () => {
    if (!checks.open || checks.dataset.loaded) return;
    checks.dataset.loaded = "loading";
    results.textContent = "Checking statements…";
    try {
      const rows = await request(pathFor(report) + "/reconciliations");
      results.replaceChildren();
      for (const row of rows) {
        const item = disclosure(row.period + " · " + row.formula + " · " + row.outcome.replaceAll("_", " "));
        item.append(el("p", row.reason || ("Difference " + row.difference + " · Rounding tolerance ±" + row.tolerance + " in reported units")));
        for (const cell of row.inputs) {
          item.append(el("p", cell.label + " · " + cell.raw + " " + (cell.unit || "")), link("PDF page " + cell.page + ", table " + cell.table + ", row " + cell.row, pathFor(report) + "/pdf#page=" + cell.page));
        }
        results.append(item);
      }
    } catch (error) {
      results.textContent = error.message;
      delete checks.dataset.loaded;
    }
  };
  details.append(form, tables, checks, remove);
  details.showModal();
}

async function loadLibrary() {
  statusText($("#library-status"));
  try {
    const saved = await request("/documents");
    for (const report of saved) {
      if (!reports.some(existing => existing.document_id === report.document_id)) reports.push(report);
    }
    if (!selected.size && reports.length) selected.add(reports[0].document_id);
    renderLibrary();
  } catch (error) {
    $("#uploaded-reports").textContent = "Could not load reports. Reload to try again.";
    statusText($("#library-status"), error.message, true);
    $("#desk-state").textContent = "Unavailable";
    const retry = el("button","Retry loading reports");
    retry.onclick = loadLibrary;
    $("#uploaded-reports").replaceChildren(retry);
    $("#overview").textContent = "The library could not load. Check the connection and retry.";
  } finally { $("#uploaded-reports").setAttribute("aria-busy", "false"); }
}

all("[data-icon]").forEach(node => node.prepend(icon(node.dataset.icon)));
all("[data-close]").forEach(node => node.onclick = () => node.closest("dialog").close());
$("#help").onclick = () => $("#guide-dialog").showModal();
filter.oninput = renderLibrary;
$("#search-toggle").onclick = () => {
  filter.hidden = !filter.hidden;
  $("#search-toggle").setAttribute("aria-expanded", String(!filter.hidden));
  if (filter.hidden) { filter.value = ""; renderLibrary(); } else filter.focus();
};
all(".modes input").forEach(input => input.onchange = () => {
  if (input.name === "research-method") { updateScope(); return; }
  if (!comparing()) {
    const first = currentReports()[0] || reports[0];
    selected.clear();
    if (first) selected.add(first.document_id);
  }
  clearResult();
  renderLibrary();

});

request("/workspace-settings").then(config => {
  const text = `Configured for ${config.retrieval} · ${config.answers}`;
  $("#technology").textContent = $("#settings").textContent = text;
}).catch(() => { $("#settings").textContent = "Provider settings are unavailable."; });
