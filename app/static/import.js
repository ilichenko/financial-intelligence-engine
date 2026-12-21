"use strict";

const importer = $("#importer");
const files = $("#report-files");
const uploadForm = $("#upload-section");
const uploadStatus = $("#upload-status");
const uploadButton = $("#upload-button");
const pending = [];
let importing = false;
let currentUpload = null;
const cancelUpload = $("#cancel-upload");
cancelUpload.onclick = () => currentUpload?.abort();

function openImport(panel = "upload-section") {
  if (!importer.open) importer.showModal();
  for (const option of all("[data-panel]")) {
    const active = option.dataset.panel === panel;
    option.setAttribute("aria-pressed", String(active));
    $("#" + option.dataset.panel).hidden = !active;
  }
}

function lockImport(busy) {
  importing = busy;
  importer.setAttribute("aria-busy", String(busy));
  for (const control of importer.querySelectorAll("button,input")) control.disabled = busy;
  cancelUpload.disabled = false;
  uploadButton.disabled = !pending.length || busy;
}

function finishImport() {
  importer.close();
  if (narrow.matches) showLibrary(false);
  question.focus();
}

function updateQueue() {
  uploadButton.hidden = !pending.length;
  uploadButton.disabled = !pending.length || importing;
  uploadButton.textContent = pending.length === 1 ? "Upload report" : `Upload ${pending.length} reports`;
}

function queueFiles(chosen) {
  if (importing || !chosen.length) return;
  openImport();
  statusText(uploadStatus);
  if (pending.length + chosen.length > 5) return statusText(uploadStatus, "Choose up to five PDFs at a time.", true);
  for (const file of chosen) {
    if (!/\.pdf$/i.test(file.name) || !file.size || file.size > 20 * 1024 * 1024) {
      statusText(uploadStatus, `${file.name} must be a non-empty PDF up to 20 MB.`, true);
      continue;
    }
    const row = el("div", "", "queued");
    row.dataset.state = "queued";
    const header = el("div", "", "row");
    const state = el("small", `${(file.size / 1048576).toFixed(2)} MB · Ready to upload`);
    const labels = disclosure("Report labels (optional)");
    const fields = el("div", "", "fields");
    metadataFields(fields, {}, false);
    labels.append(fields);
    const progress = el("progress");
    progress.hidden = true;
    progress.setAttribute("aria-label", `Upload ${file.name}`);
    const item = {file, row, state, labels, fields, progress};
    const remove = button(`Remove ${file.name}`, "x", () => {
      pending.splice(pending.indexOf(item), 1);
      row.remove();
      statusText(uploadStatus);
      updateQueue();
    });
    header.append(icon("file"), el("strong", file.name), remove);
    row.append(header, state, progress, labels);
    $("#pending-list").append(row);
    pending.push(item);
  }
  updateQueue();
}

function upload(item) {
  const {file, fields, progress, state} = item;
  const form = new FormData();
  form.append("file", file);
  for (const input of fields.querySelectorAll("input")) {
    if (input.value.trim()) form.append(input.name, input.value.trim());
  }
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/documents");
    xhr.responseType = "json";
    progress.hidden = false;
    progress.removeAttribute("value");
    statusText(state, "Uploading PDF…");
    item.row.dataset.state = "uploading";
    currentUpload = xhr;
    xhr.timeout = 180000;
    xhr.ontimeout = () => reject(new Error("Upload timed out. Reload the library before retrying."));
    xhr.onabort = () => reject(new DOMException("Stopped waiting. Check the library before retrying.", "AbortError"));
    xhr.upload.onprogress = event => {
      if (!event.lengthComputable || !event.total) return;
      progress.value = event.loaded / event.total;
      state.textContent = `Uploading · ${Math.floor(progress.value * 100)}%`;
    };
    xhr.upload.onload = () => {
      item.row.dataset.state = "processing";
      progress.removeAttribute("value");
      state.textContent = "Reading PDF pages and saving the report…";
    };
    xhr.onload = () => xhr.status === 201 && xhr.response?.document_id
      ? resolve(xhr.response) : reject(requestError(xhr.status, xhr.response));
    xhr.onerror = () => reject(new Error("Connection lost. Check the library before retrying."));
    xhr.send(form);
  });
}

uploadForm.onsubmit = async event => {
  event.preventDefault();
  if (importing || !pending.length) return;
  lockImport(true);
  cancelUpload.hidden = false;
  uploadButton.hidden = true;
  const batch = [...pending];
  let completed = 0;
  for (const [index, item] of batch.entries()) {
    statusText(uploadStatus, `Processing report ${index + 1} of ${batch.length}…`);
    item.labels.open = false;
    try {
      const report = await upload(item);
      addReport(report);
      pending.splice(pending.indexOf(item), 1);
      item.row.remove();
      completed++;
    } catch (error) {
      item.row.dataset.state = "error";
      item.progress.hidden = true;
      statusText(item.state, error.message, true);
      if (error.name === "AbortError") break;
    }
  }
  currentUpload = null;
  cancelUpload.hidden = true;
  lockImport(false);
  updateQueue();
  if (pending.length) {
    statusText(uploadStatus, `${completed} saved. ${pending.length} pending. Remove a file or retry.`, true);
    return;
  }
  statusText(uploadStatus);
  const review = reports.slice(0, completed).some(report => !report.metadata_confirmed);
  statusText($("#library-status"), `${completed} added.${review ? " Open report details to review labels." : ""}`);
  finishImport();
};

all("[data-add]").forEach(node => node.onclick = () => {
  openImport();
  if (node.hasAttribute("data-drop")) files.click();
});
all("[data-panel]").forEach(node => node.onclick = () => openImport(node.dataset.panel));
$("#find-reports").onclick = () => openImport("sec-search-form");
importer.oncancel = event => { if (importing) event.preventDefault(); };
$("#dropzone").onclick = () => files.click();
files.onchange = () => {
  queueFiles([...files.files]);
  files.value = "";
};
for (const zone of all("[data-drop]")) {
  zone.ondragover = event => { event.preventDefault(); zone.classList.add("dragging"); };
  zone.ondragleave = () => zone.classList.remove("dragging");
  zone.ondrop = event => {
    event.preventDefault();
    zone.classList.remove("dragging");
    queueFiles([...event.dataTransfer.files]);
  };
}

metadataFields($("#url-import-form .fields"), {filing_type: "10-K"});
$("#url-import-form").onsubmit = async event => {
  event.preventDefault();
  const form = event.target;
  const data = Object.fromEntries(new FormData(form));
  const status = form.querySelector("[role=status]");
  lockImport(true);
  statusText(status, "Fetching and reading the PDF…");
  try {
    addReport(await request("/documents/from-url", {...jsonBody(data), signal:AbortSignal.timeout(60000)}));
    form.reset();
    form.elements.filing_type.value = "10-K";
    statusText(status);
    finishImport();
  } catch (error) {
    statusText(status, error.message, true);
  } finally { lockImport(false); }
};

$("#sec-search-form").onsubmit = async event => {
  event.preventDefault();
  const form = event.target;
  const status = form.querySelector("[role=status]");
  const results = $("#sec-search-results");
  const submit = form.querySelector("button");
  submit.disabled = true;
  results.replaceChildren();
  statusText(status, "Searching SEC EDGAR…");
  try {
    const filings = await request("/reports/search?q=" + encodeURIComponent($("#sec-query").value.trim()));
    statusText(status, filings.length ? "" : "No annual filings found. Try another ticker.");
    for (const filing of filings) {
      const article = el("article");
      article.append(el("strong", [filing.company_name, filing.form, period(filing)].filter(Boolean).join(" · ")),
        el("small", "Filed " + filing.filing_date), link("Open filing", filing.filing_url), link("Open document", filing.document_url));
      results.append(article);
    }
  } catch (error) {
    statusText(status, error.message, true);
  } finally { submit.disabled = false; }
};
