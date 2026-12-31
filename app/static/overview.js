"use strict";

let overviewKey;
const overview = $("#overview");

function amount(raw) {
  const clean = raw.replace(/[$€£¥,%\s]/g, "").replace(/^\((.*)\)$/, "-$1");
  return /^-?\d+(\.\d+)?$/.test(clean) ? Number(clean) : NaN;
}

function plot(node, report, row) {
  const sorted = [...row].sort((a,b) => a.period_label.localeCompare(b.period_label));
  const first = sorted[0];
  const values = sorted.map(cell => amount(cell.raw_value));
  const title = el("div", "", "row");
  title.append(el("h3", first.reported_label), link("PDF p. " + first.page_number + " ↗", pathFor(report) + "/pdf#page=" + first.page_number));
  node.replaceChildren(title, el("small", first.unit_context || "Scale not specified · see original table"));
  if (!values.every(Number.isFinite) || new Set(sorted.map(c => c.period_label)).size !== sorted.length) {
    node.append(el("p","Ambiguous periods or values. Check the original row before comparing."));
    return;
  }
  const low = Math.min(0,...values), high = Math.max(0,...values);
  const range = high - low || 1;
  const chart = el("div","","chart");
  chart.style.setProperty("--zero", -low/range*100+"%");
  for (const [index, cell] of sorted.entries()) {
    const column = el("div","","column");
    const bar = el("div","","bar");
    bar.style.height = Math.abs(values[index])/range*100+"%";
    bar.style.bottom = (Math.min(0,values[index])-low)/range*100+"%";
    const value = el("strong",cell.raw_value);
    value.style.bottom = (Math.max(0,values[index])-low)/range*100+"%";
    column.append(bar,value,el("span",cell.period_label));
    chart.append(column);
  }
  node.append(chart,el("small","Reported values · Zero baseline · Table "+first.table_index+" / row "+first.row_index));
  revealContent(node);
}

function showFacts(report, facts) {
  const rows = new Map();
  for (const cell of facts) {
    const key = JSON.stringify([cell.page_number,cell.table_index,cell.row_index,cell.reported_label,cell.unit_context,cell.scope,cell.value_type]);
    if (!rows.has(key)) rows.set(key,[]);
    rows.get(key).push(cell);
  }
  const series = [...rows.values()].sort((a,b) => Number(b[0].scope==="consolidated")-Number(a[0].scope==="consolidated") || b.length-a.length);
  if (!series.length) {
    overview.append(el("p","No recognized financial rows. Ask about the report text or check the original PDF.","notice"));
    return;
  }
  const metrics = el("div","","metrics");
  const graphic = el("section","","graphic");
  const heading = el("div","","row");
  heading.append(el("h2","Statement explorer"),el("small","Extracted · verify against PDF"));
  const body = el("div","","sheet");
  const table = grid(["Reported line","Period","As printed","PDF"],[]);
  for (const row of series) {
    const cell = row[0];
    const select = el("button");
    select.type = "button";
    select.append(el("span",cell.reported_label),el("small","p. "+cell.page_number));
    select.onclick = () => {
      for (const item of metrics.children) item.setAttribute("aria-pressed", String(item === select));
      plot(graphic,report,row);
    };
    metrics.append(select);
    for(const entry of row) {
      const tr = table.querySelector("tbody").insertRow();
      const label = el("th",entry.reported_label);
      label.scope="row";
      label.append(el("small",entry.unit_context || "Scale unspecified"));
      tr.append(label);
      tr.insertCell().textContent=entry.period_label;
      tr.insertCell().textContent=entry.raw_value;
      tr.insertCell().append(link("p. "+entry.page_number,pathFor(report)+"/pdf#page="+entry.page_number));
    }
  }
  body.append(metrics,graphic);
  const raw = disclosure("All extracted cells · "+facts.length);
  raw.append(table);
  const highlights = el("div", "", "highlights");
  const featured = new Set();
  for (const [index, row] of series.entries()) {
    const cell = row[0];
    if (featured.size === 3) break;
    if (cell.scope !== "consolidated" || featured.has(cell.metric) || row.length < 2 || new Set(row.map(c=>c.period_label)).size !== row.length) continue;
    if (!row.every(c => /^\d{4}$/.test(c.period_label) && Number.isFinite(amount(c.raw_value)))) continue;
    const latest = [...row].sort((a,b) => b.period_label.localeCompare(a.period_label))[0];
    const scale = latest.unit_context?.match(/\b(thousands|millions|billions)\b/i)?.[0];
    if (!/^\s*\(?(?:in |dollars in |amounts in |\$ in )?(?:millions|thousands|billions)\b/i.test(latest.unit_context || "")) continue;
    if (!scale || latest.value_type !== "amount" || /share/i.test(latest.reported_label)) continue;
    const tile = el("button");
    tile.title = "Chart " + latest.reported_label + " across periods";
    tile.append(el("span",latest.reported_label), el("strong",latest.raw_value),
      el("small", "FY " + latest.period_label + " · " + scale + " · p. " + latest.page_number));
    tile.onclick = () => {
      const target = metrics.children[index];
      target.click();
      target.focus({preventScroll:true});
      target.scrollIntoView({block:"nearest",inline:"nearest"});
    };
    highlights.append(tile);
    featured.add(cell.metric);
  }
  if (featured.size) overview.append(highlights);
  overview.append(heading,body,raw);
  metrics.firstElementChild.click();
}

async function showOverview(chosen) {
  const key = JSON.stringify(chosen.map(r=>[r.document_id,identity(r),r.filing_type])) + comparing();
  if (key === overviewKey) return;
  overviewKey = key;
  overview.replaceChildren(el("div", comparing() ? "Comparison set" : "Filing overview","kicker"));
  if (comparing() || !chosen.length) {
    overview.append(el("h1",chosen.length+" filings selected"),el("p","Choose two to five filings, then ask a question. Check that the fiscal periods, units and currency match."));
    for (const report of chosen) {
      const row = el("div","","selection");
      row.append(el("h3",identity(report)),link(report.filename+" ↗",pathFor(report)+"/pdf"));
      overview.append(row);
    }
    return;
  }
  const report = chosen[0];
  const head = el("div","","row");
  head.append(el("h1",nameOf(report)),link("Original PDF ↗",pathFor(report)+"/pdf"));
  const metadata = el("p",[period(report), report.filing_type, report.page_count+(report.page_count===1?" page":" pages"), report.filename].filter(Boolean).join("   /   "));
  const loading = el("p","Reading financial rows…","notice");
  loading.role="status";
  overview.append(head,metadata,loading);
  try {
    const data = await request(pathFor(report)+"/financial-facts");
    if (overviewKey !== key) return;
    loading.remove();
    showFacts(report,data.facts);
  } catch {
    if (overviewKey !== key) return;
    loading.textContent="The financial rows could not load. You can still ask a question. ";
    const retry=el("button","Retry");
    retry.onclick=()=>{overviewKey=null;showOverview(chosen);};
    loading.append(retry);
  }
}

loadLibrary();
