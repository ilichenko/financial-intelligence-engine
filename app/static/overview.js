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
  for (const fraction of high === low ? [0] : [0, .5, 1]) {
    const tick = low + range * fraction;
    const axis = el("div", new Intl.NumberFormat("en", {maximumSignificantDigits: 4}).format(tick), "chart-axis");
    axis.style.bottom = fraction * 100 + "%";
    chart.append(axis);
  }
  for (const [index, cell] of sorted.entries()) {
    const column = el("div","","column");
    const bar = el("div","","bar");
    column.style.setProperty("--lag", Math.min(index, 6)*55+"ms");
    if (values[index] < 0) bar.style.transformOrigin = "top";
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
    if (!/^\s*\(?(?:in |dollars in |amounts in |\$ in |[A-Z]{3} in )?(?:millions|thousands|billions)\b/i.test(latest.unit_context || "")) continue;
    if (!scale || latest.value_type !== "amount" || /share/i.test(latest.reported_label)) continue;
    const tile = el("button");
    tile.title = "Chart " + latest.reported_label + " across periods";
    tile.append(el("span",latest.reported_label), el("strong",latest.raw_value),
      el("small", "FY " + latest.period_label + " · " + latest.unit_context.replace(/^\(|\)$/g, "") + " · p. " + latest.page_number));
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
  if (overviewKey != null) turnPage();
  overviewKey = key;
  overview.replaceChildren();
  const caption = $("#caption");
  caption.replaceChildren();
  if (comparing() || !chosen.length) {
    caption.append(el("h1",chosen.length+" filings selected"),el("p","Choose two to five filings, then ask a question. Check that the fiscal periods, units and currency match."));
    for (const report of chosen) {
      const row = el("div","","selection");
      row.append(el("h3",identity(report)),link(report.filename+" ↗",pathFor(report)+"/pdf"));
      overview.append(row);
    }
    return;
  }
  const report = chosen[0];
  const head = el("div","","row");
  const title = report.company_name || report.filename.replace(/\.pdf$/i, "").replace(/[-_]+/g," ");
  head.append(el("h1",title));
  const metadata = el("p",[report.filing_type, report.page_count+(report.page_count===1?" page":" pages"), report.company_name ? report.filename : ""].filter(Boolean).join(" · "));
  const loading = el("p","Reading financial rows…","notice");
  loading.role="status";
  caption.append(el("div",period(report) || "Annual filing","edition"),head,metadata,
    link("Read original PDF ↗",pathFor(report)+"/pdf"));
  overview.append(loading);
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

// Curved sheets evoke the engraved linework on printed financial documents.
function drawFolio() {
  const ns = "http://www.w3.org/2000/svg";
  const art = document.createElementNS(ns, "svg");
  art.setAttribute("viewBox", "0 0 760 320");
  art.setAttribute("preserveAspectRatio", "none");
  for (let i = 0; i < 96; i++) {
    const t = i / 95;
    const sheet = document.createElementNS(ns, "path");
    sheet.setAttribute("fill", `hsl(${224+t*7} 78% ${44+36*t}%)`);
    art.append(sheet);
  }
  $("#engraving").append(art);
  $("#start").append(art.cloneNode(true));
}

// Bend each sheet around its fixed lower edge. At rest the two covers
// share the same geometry and require no animation frames.
function bindFolio(host) {
  const svg = host.querySelector("#engraving > svg, :scope > svg");
  const sheets = all("path", svg);
  let turning = false;
  let frame = 0, start = null, last = 0, visible = false;
  let focus = .55, target = .55, lift = 0, pressure = 0;
  const enabled = () => visible && !document.hidden && !lessMotion.checked && !reducedMotion.matches;

  function paint(progress) {
    sheets.forEach((sheet, i) => {
      const t = i / (sheets.length - 1);
      const phase = Math.max(0, Math.min(1, (progress - .38*t) / .62));
      const fold = turning ? 0 : (1-phase)**3;
      const crest = Math.sin(phase*Math.PI)**2;
      const bend = lift * Math.exp(-12*(t-focus)**2);
      const x = 20 + t*565;
      const edge = x + 104 - 84*fold + 16*crest + 24*bend;
      const base = 222 - 132*Math.sin(t*Math.PI*.83);
      const y = base + 322*fold - 13*crest - 30*bend;
      const rise = 95*Math.cos(t*Math.PI*1.65) + 40*crest + 18*bend;
      sheet.setAttribute("d", `M${x} 365 Q${(edge+x)/2-4} ${y+rise} ${edge} ${y}
        C${edge+70} ${y-rise} ${edge+94} ${y+rise*1.6} ${edge+174} ${y-32} L${x+192} 390Z`);
    });
  }

  function tick(now) {
    frame = 0;
    if (!enabled()) return reset();
    const ease = 1 - Math.exp(-Math.min(now-last, 50)/95);
    last = now;
    focus += (target-focus)*ease;
    lift += (pressure-lift)*ease;
    const progress = start === null ? 1 : Math.min(1, (now-start)/(turning ? 760 : 1050));
    const moving = Math.abs(pressure-lift) + Math.abs(target-focus) > .001;
    if (!moving) lift = pressure;
    paint(progress);
    if (progress < 1 || moving) schedule();
  }
  function schedule() {
    if (!frame && enabled()) frame = requestAnimationFrame(tick);
  }
  function reset() {
    cancelAnimationFrame(frame);
    frame = lift = pressure = 0;
    start = null;
    paint(1);
  }
  function open(change = false) {
    if (!enabled()) return;
    turning = change;
    start = performance.now();
    schedule();
  }

  host.addEventListener("pointermove", event => {
    if (event.pointerType === "touch" || !enabled()) return;
    const box = svg.getBoundingClientRect();
    const x = (event.clientX-box.left)/box.width;
    target = Math.max(0, Math.min(1, (x-.15)*1.3));
    pressure = Math.max(0, Math.min(1, x*4)) * Math.max(0, 1 - .85*(event.clientY-box.top)/box.height);
    schedule();
  });
  host.addEventListener("pointerleave", () => { pressure = 0; schedule(); });
  for (const [source, event] of [[lessMotion,"change"], [reducedMotion,"change"], [document,"visibilitychange"]]) {
    source.addEventListener(event, reset);
  }
  let first = true;
  new IntersectionObserver(([entry]) => {
    visible = entry.isIntersecting;
    if (!visible) {
      if (!first) reset();
      return;
    }
    if (first) open();
    first = false;
  }).observe(host);
  paint(lessMotion.checked || reducedMotion.matches ? 1 : 0);
  return () => open(true);
}
drawFolio();
const turnPage = bindFolio($("#cover"));
bindFolio($("#start"));
loadLibrary();
