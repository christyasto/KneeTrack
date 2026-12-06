import {ring, lineChart, sparkline, paceScale, bendGauge, timeline, areaChart} from "/static/charts.js";

const $ = selector => document.querySelector(selector);
let actor, capabilities, patientId, selectedFile, currentSession, currentXHR, pollTimer, monitorTimer;
let historyCursor = null, patientCursor = null, segmentCursor = null;
let historyItems = [], patientItems = [], segmentItems = [], pendingCreate = null, verifiedURL = null;
let scoreBySession = {}, insightsLoadedFor = null, hiddenPatients = new Set(), patientProgress = {};
const terminal = ["ready", "rejected", "failed", "expired"];
const labels = {heel_slide:"Heel slide", seated_knee_extension:"Seated knee extension", sit_to_stand:"Sit to stand",
  none_detected:"None detected", exercise_detected:"Exercise detected", uncertain:"Uncertain",
  draft:"Ready to upload", uploading:"Uploading", upload_failed:"Upload interrupted", verifying:"Verifying file",
  processing:"Analysing recording", ready:"Ready", rejected:"Rejected", failed:"Failed", expired:"Expired",
  repetition_candidate:"Repetition candidate", background_window:"Background window"};
const statusText = {healthy_range:"In healthy range", on_track:"On track", progressing:"Making progress", needs_attention:"Needs attention", not_enough_data:"Not enough data"};
const statusTone = {healthy_range:"good", on_track:"good", progressing:"info", needs_attention:"attention", not_enough_data:"muted"};
const goodFlags = new Set(["Improving","Reached healthy range"]);
const exerciseInfo = {
  heel_slide:{image:"/static/img/exercise-heel-slide.jpg", how:"Lie on your back and slide your heel towards you, then straighten the leg again."},
  seated_knee_extension:{image:"/static/img/exercise-seated-knee-extension.webp", how:"Sit tall and straighten the knee until the leg is level, then lower it slowly."},
  sit_to_stand:{image:"/static/img/exercise-sit-to-stand.webp", how:"Stand up from a chair without using your hands, then sit back down with control."}};
const fmt = value => value === null || value === undefined ? "—" : new Intl.NumberFormat("en",{maximumFractionDigits:2}).format(value);
const when = value => value ? new Intl.DateTimeFormat("en",{timeZone:"UTC",dateStyle:"medium",timeStyle:"short",hour12:false}).format(new Date(value)) : "Recording time unknown";
const shortDate = value => value ? new Intl.DateTimeFormat("en",{timeZone:"UTC",day:"numeric",month:"short"}).format(new Date(value)) : "—";
const initials = name => (name || "?").split(/\s+/).map(part => part[0]).join("").slice(0,2).toUpperCase();
function node(tag, text, className) {
  const element = document.createElement(tag);
  if (text !== undefined && text !== null) element.textContent = text;
  if (className) element.className = className;
  return element;
}
function el(tag, className, children = []) { const element = node(tag, undefined, className); element.append(...children); return element; }
function chip(text, tone) { return node("span", text, "chip " + (tone || "")); }
function table(headers, rows) {
  const wrap = node("div",undefined,"table-wrap"), grid = node("table"), head = node("tr");
  for (const title of headers) { const cell = node("th",title); cell.scope = "col"; head.append(cell); }
  const thead = node("thead"); thead.append(head); grid.append(thead);
  const body = node("tbody");
  for (const cells of rows) {
    const row = node("tr");
    for (const value of cells) {
      const cell = node("td"); cell.append(value instanceof Node ? value : document.createTextNode(String(value))); row.append(cell);
    }
    body.append(row);
  }
  grid.append(body); wrap.append(grid); return wrap;
}
function message(error) {
  return error.message + (error.requestId ? " Reference: " + error.requestId : "") +
    (error.retryAfter ? " Try after " + error.retryAfter + " seconds." : "");
}
function report(error, target="#global-error") {
  const element = $(target); element.hidden = false; element.textContent = message(error); element.focus?.();
}
function clearError(target="#global-error") { $(target).textContent = ""; if(target === "#global-error") $(target).hidden = true; }
function clearDownload() {
  if (verifiedURL) URL.revokeObjectURL(verifiedURL);
  verifiedURL = null; $("#save-download").hidden = true; $("#download-state").textContent = "";
}
async function api(path, options={}) {
  const headers = {...(options.headers || {})};
  if (options.method && options.method !== "GET") headers["X-CSRF-Token"] = actor.csrf_token;
  const response = await fetch(path,{...options,headers,credentials:"same-origin",cache:"no-store"});
  const data = response.status === 204 ? null : await response.json().catch(() => null);
  if (!response.ok || (response.status !== 204 && data === null)) {
    const error = new Error(data?.error?.message || "The request could not be completed. Check server status before retrying.");
    error.status = response.status; error.code = data?.error?.code; error.requestId = data?.error?.request_id;
    error.retryAfter = response.headers.get("Retry-After");
    if (response.status === 401) {
      if (/^\/(sessions|patients)\/[a-f0-9-]{36}$|^\/(monitoring|drift-scenarios)$/.test(location.pathname)) sessionStorage.setItem("knee:return_to",location.pathname);
      clearDownload(); location.replace("/auth/login");
    }
    throw error;
  }
  return data;
}
function hashBlob(blob) {
  return new Promise((resolve,reject) => {
    if (!isSecureContext || !globalThis.crypto?.subtle) return reject(new Error("Use trusted HTTPS to prepare and verify files."));
    const worker = new Worker("/static/hash-worker.js");
    worker.onmessage = event => { worker.terminate(); event.data.error ? reject(new Error(event.data.error)) : resolve(event.data.hash); };
    worker.onerror = () => { worker.terminate(); reject(new Error("File hashing failed. No file was submitted.")); };
    worker.postMessage(blob);
  });
}
function setHeading(eyebrow, title, subtitle) {
  $("#page-eyebrow").textContent = eyebrow; $("#page-title").textContent = title; $("#page-subtitle").textContent = subtitle || "";
  document.title = title + " · KneeTrack";
}
function showView(id) {
  for (const view of ["#home-view","#patient-view","#detail-view","#monitoring-view","#drift-view"]) $(view).hidden = view !== id;
}

/* ---------- Navigation ---------- */
function renderNav() {
  const items = actor.role === "patient" ? [["/","My recovery","◎"],["/live","Live brace","●"]] : [["/","Patients","◎"],["/monitoring","Monitoring","∿"],["/drift-scenarios","Drift scenarios","≋"],["/live","Live brace","●"]];
  const nav = $("#nav"); nav.replaceChildren();
  for (const [href, text, icon] of items) {
    const link = node("a", undefined, "nav-link"); link.href = href;
    link.append(node("span", icon, "nav-icon"), node("span", text));
    const active = href === "/" ? !/^\/(monitoring|drift-scenarios)/.test(location.pathname) : location.pathname.startsWith(href);
    if (active) link.setAttribute("aria-current","page");
    nav.append(link);
  }
}

/* ---------- Upload (unchanged protocol) ---------- */
function checkFile(file) {
  if (!file || !file.name.toLowerCase().endsWith(".csv")) throw new Error("Choose one original CSV recording.");
  if (!file.size || file.size > capabilities.max_file_size_bytes) throw new Error("Choose a nonempty CSV no larger than 20 MiB.");
}
const MONTHS = ["jan","feb","mar","apr","may","jun","jul","aug","sep","oct","nov","dec"];
/** Recording time from a file name such as "1 - 28 Oct - severe.csv" or "2026-10-28.csv" (09:00 UTC); "" if none. */
function dateFromName(name) {
  const pad = n => String(n).padStart(2,"0");
  let iso = name.match(/(20\d\d)-(\d\d)-(\d\d)/);
  if (iso) return `${iso[1]}-${iso[2]}-${iso[3]}T09:00`;
  const m = name.match(/(\d{1,2})[\s_-]*(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*/i);
  if (!m) return "";
  const now = new Date(), month = MONTHS.indexOf(m[2].toLowerCase());
  let year = now.getUTCFullYear();
  if (Date.UTC(year, month, Number(m[1]), 9) > now.getTime()) year -= 1;
  return `${year}-${pad(month + 1)}-${pad(m[1])}T09:00`;
}
let batch = [];
function renderBatch() {
  const holder = $("#batch-list"); holder.replaceChildren();
  holder.hidden = batch.length < 2; $("#single-time").hidden = batch.length > 1;
  if (batch.length < 2) return;
  holder.append(node("p", batch.length + " recordings · uploaded one after another, in this order. Leave a date empty if the time is unknown.", "fine"));
  batch.forEach((item, index) => {
    const date = node("input"); date.type = "datetime-local"; date.value = item.recorded; date.setAttribute("aria-label", "Recording time for " + item.file.name);
    date.disabled = item.state !== "waiting"; date.addEventListener("change", () => { item.recorded = date.value; });
    const state = node("span", item.message || "Waiting", "chip " + ({done:"good", failed:"attention", working:"info"}[item.state] || ""));
    const row = el("div","batch-row",[node("span", String(index + 1), "batch-index"),
      el("div","batch-name",[node("strong", item.file.name), node("span", fmt(item.file.size / 1048576) + " MiB", "fine")]), date, state]);
    if (item.session) { const link = node("a","Open","button-link"); link.href = "/sessions/" + item.session; row.append(link); }
    holder.append(row);
  });
}
function selectFile() {
  clearError("#upload-error");
  const files = [...$("#recording").files];
  selectedFile = files[0];
  try {
    if (!files.length) throw new Error("Choose one original CSV recording.");
    files.forEach(checkFile);
    batch = files.length > 1 ? files.sort((a, b) => a.name.localeCompare(b.name, "en", {numeric: true}))
      .map(file => ({file, recorded: dateFromName(file.name), state: "waiting"})) : [];
    if (files.length === 1) {
      const guess = dateFromName(selectedFile.name);
      if (guess) { $("#unknown-time").checked = false; $("#recorded-at").disabled = false; $("#recorded-at").value = guess; }
    }
    renderBatch();
    $("#selection").textContent = files.length > 1 ? files.length + " files selected" : selectedFile.name + " · " + fmt(selectedFile.size / 1048576) + " MiB";
    $("#analyse").textContent = files.length > 1 ? "Upload and analyse all " + files.length : "Upload and analyse";
    $("#confirmation").textContent = "Uploading for " + actor.display_name + ". Check the account and recording time" + (files.length > 1 ? "s" : "") + " before continuing.";
    $("#analyse").disabled = !capabilities.analysis_ready;
  } catch(error) { batch = []; renderBatch(); $("#analyse").disabled = true; report(error,"#upload-error"); }
}
async function waitUntilSettled(id) {
  for (let attempt = 0; attempt < 90; attempt++) {
    const session = await statusWithRecovery(id);
    if (terminal.includes(session.status)) return session;
    await new Promise(resolve => setTimeout(resolve, 1500));
  }
  throw new Error("Analysis is taking longer than expected. Check the session history.");
}
async function submitBatch() {
  $("#recording").disabled = true;
  let failures = 0;
  for (const item of batch) {
    if (item.state === "done") continue;
    item.state = "working"; item.message = "Preparing"; renderBatch();
    try {
      const hash = await hashBlob(item.file);
      const body = {recorded_at: item.recorded ? item.recorded + ":00Z" : null, input_format: "raw_brace_csv_v1",
        file: {name: item.file.name, size_bytes: item.file.size, sha256: hash}};
      item.key = item.key || crypto.randomUUID();
      const session = await api("/v1/sessions",{method:"POST",headers:{"Content-Type":"application/json","Idempotency-Key":item.key},body:JSON.stringify(body)});
      item.session = session.id; item.message = "Uploading"; renderBatch();
      await uploadBytes(session, item.file);
      item.message = "Analysing"; renderBatch();
      const settled = await waitUntilSettled(session.id);
      item.state = settled.status === "ready" ? "done" : "failed";
      item.message = settled.status === "ready" ? "Ready" : labels[settled.status] || settled.status;
      if (item.state === "failed") failures++;
    } catch (error) {
      item.state = "failed"; item.message = "Failed"; failures++;
      report(new Error(item.file.name + ": " + message(error)), "#upload-error");
    }
    renderBatch();
  }
  $("#recording").disabled = false;
  $("#upload-state").textContent = failures ? `${batch.length - failures} of ${batch.length} analysed. Press upload again to retry the failed ones.` :
    `All ${batch.length} recordings analysed.`;
  if (!failures) { batch = []; $("#recording").value = ""; $("#analyse").textContent = "Upload and analyse"; }
  if (actor.role === "patient") await showPatientHome().catch(report);
}
function uploadBytes(session,file) {
  return new Promise((resolve,reject) => {
    const detailMode = !$("#detail-view").hidden;
    const progress = $(detailMode ? "#retry-progress" : "#upload-progress");
    const status = $(detailMode ? "#retry-state" : "#upload-state");
    const abort = $(detailMode ? "#retry-abort" : "#abort-upload");
    const xhr = new XMLHttpRequest(); currentXHR = xhr;
    xhr.open("PUT",session.source_upload_path); xhr.withCredentials = true; xhr.timeout = capabilities.upload_request_timeout_seconds * 1000;
    xhr.setRequestHeader("Content-Type","application/octet-stream"); xhr.setRequestHeader("X-CSRF-Token",actor.csrf_token);
    progress.hidden = false; progress.value = 0; abort.hidden = false;
    status.textContent = "Uploading the original file…";
    xhr.upload.onprogress = event => {
      if(event.lengthComputable) progress.value = event.loaded / event.total * 100;
      status.textContent = "Uploading · the server checks the file once the transfer completes.";
    };
    xhr.onload = () => {
      let body; try {body=JSON.parse(xhr.responseText);} catch {}
      if(xhr.status >= 200 && xhr.status < 300 && body?.id) resolve(body);
      else {
        const error = new Error(body?.error?.message || "The upload response is unavailable. Check server status.");
        error.requestId = body?.error?.request_id; reject(error);
      }
    };
    xhr.onerror = xhr.ontimeout = xhr.onabort = () => reject(new Error("The transfer outcome is uncertain. Checking server status…"));
    xhr.onloadend = () => {currentXHR=null; abort.hidden=true; progress.hidden=true;};
    xhr.send(file);
  });
}
async function statusWithRecovery(identifier) {
  let last;
  for (const delay of [0,1000,2000,5000]) {
    if(delay) await new Promise(resolve=>setTimeout(resolve,delay + Math.random()*150));
    try {return await api("/v1/sessions/"+identifier);}
    catch(error) {last=error; if(error.status && error.status < 500) break;}
  }
  throw last;
}
async function submitNew(event) {
  event.preventDefault(); clearError("#upload-error"); $("#analyse").disabled = true;
  if (batch.length > 1) {
    try { await submitBatch(); } finally { $("#analyse").disabled = !capabilities.analysis_ready || !batch.length; }
    return;
  }
  let session;
  try {
    checkFile(selectedFile);
    $("#upload-state").textContent = "Preparing file · computing its fingerprint…";
    const hash = await hashBlob(selectedFile);
    const recorded = $("#unknown-time").checked ? null : $("#recorded-at").value;
    if(recorded === "") throw new Error("Choose the recording time, or mark it unknown.");
    const body = {recorded_at:recorded === null ? null : recorded + ":00Z",input_format:"raw_brace_csv_v1",
      file:{name:selectedFile.name,size_bytes:selectedFile.size,sha256:hash}};
    const bodyText = JSON.stringify(body);
    if(!pendingCreate || pendingCreate.body !== bodyText) pendingCreate = {key:crypto.randomUUID(),body:bodyText};
    session = await api("/v1/sessions",{method:"POST",headers:{"Content-Type":"application/json","Idempotency-Key":pendingCreate.key},body:pendingCreate.body});
    pendingCreate = null;
    await uploadBytes(session,selectedFile);
    location.href = "/sessions/"+session.id;
  } catch(error) {
    report(error,"#upload-error");
    if(session) {
      try {await statusWithRecovery(session.id); location.href="/sessions/"+session.id;}
      catch(statusError) {report(new Error(message(statusError)+" Open history and use Check status before retrying."),"#upload-error");}
    } else {await loadHistory(false).catch(report);}
  } finally {$("#analyse").disabled = !capabilities.analysis_ready; $("#upload-state").textContent = "";}
}

/* ---------- Session lists ---------- */
function sessionCard(row) {
  const point = scoreBySession[row.id];
  const card = el("article","session-card");
  const score = node("div", point?.score ?? "–", "mini-score " + (statusTone[point?.status] || "muted"));
  const body = el("div","session-body",[node("strong", row.recorded_at ? when(row.recorded_at) : "Uploaded " + when(row.created_at)),
    node("span", point ? statusText[point.status] + (point.heel_slide?.pace_s ? " · heel slide " + fmt(point.heel_slide.pace_s) + " s/rep" : "") :
      row.summary ? labels[row.summary.outcome] : labels[row.status] || row.status, "fine")]);
  const link = node("a","Open session","button-link"); link.href="/sessions/"+row.id;
  card.append(score, body, chip(labels[row.status] || row.status, row.status === "ready" ? "good" : ["failed","rejected","expired"].includes(row.status) ? "attention" : "info"), link);
  return card;
}
function renderHistory(target = "#history") {
  const holder = $(target); holder.replaceChildren();
  if(!historyItems.length) holder.append(el("div","empty",[node("p","No recordings yet. Upload your first brace recording to see your results.","muted")]));
  else holder.append(...historyItems.map(sessionCard));
  $("#more-history").hidden = !historyCursor;
}
async function loadHistory(append=false, target="#history") {
  if(!patientId) return;
  clearError(); if (target === "#history") $("#history-panel").hidden = false;
  let path = "/v1/sessions?patient_id="+encodeURIComponent(patientId);
  if(append && historyCursor) path+="&cursor="+encodeURIComponent(historyCursor);
  try {
    const page = await api(path);
    historyItems = append ? historyItems.concat(page.items) : page.items; historyCursor=page.next_cursor;
    renderHistory(target); if (target === "#history") $("#history-note").textContent = "Each result stays exactly as it was produced, even after model updates.";
  } catch(error) {
    if (target === "#history") $("#history-note").textContent = "History could not be fully loaded. Previously loaded rows are retained.";
    throw error;
  }
}

/* ---------- Trend charts (patient home and therapist patient page) ---------- */
function trendCards(progress, holder) {
  holder.replaceChildren();
  const points = progress.points, side = progress.tracked_side === "L" ? "left" : "right", ref = progress.reference;
  if (points.length < 2) {
    holder.append(el("section","card empty-card",[node("p","Trends appear after two analysed sessions.","muted")]));
    return;
  }
  const x = p => shortDate(p.recorded_at || p.created_at);
  const card = (eyebrow, title, chart, note) => el("section","card chart-card",[
    el("div","section-heading",[el("div","",[node("p",eyebrow,"eyebrow"),node("h2",title)])]), chart, node("p",note,"fine")]);
  holder.append(
    card("Overall","Recovery score",lineChart({series:[{name:"Score",cls:"score",values:points.map(p=>({x:x(p),y:p.score}))}],
      refs:[{y:90,label:"Healthy range",cls:"healthy"},{y:80,label:"On track",cls:"healthy"},{y:60,label:"Attention",cls:"severe"}],yMin:0,yMax:100,yLabel:"Recovery score"}),
      `Based on the ${side} knee: pace of heel slides and knee extensions, and heel-slide bend.`),
    card(`Pace · ${side} knee`,"Seconds per heel slide",lineChart({series:[{name:"Heel slide",cls:"heel_slide",values:points.map(p=>({x:x(p),y:p.heel_slide.pace_s}))}],
      refs:[{y:ref.healthy.heel_slide_pace_s,label:"Healthy",cls:"healthy"},{y:ref.severe.heel_slide_pace_s,label:"Severe",cls:"severe"}],
      yLabel:"Seconds per heel slide",format:v=>v+" s"}),"Lower is better: a recovering knee moves more freely."),
    card(`Bend · ${side} knee`,"Heel-slide peak bend",lineChart({series:[{name:"Peak bend",cls:"heel_slide",values:points.map(p=>({x:x(p),y:p.heel_slide.peak_bend_deg}))}],
      refs:[{y:ref.healthy.heel_slide_bend_deg,label:"Healthy",cls:"healthy"},{y:ref.severe.heel_slide_bend_deg,label:"Severe",cls:"severe"}],
      yLabel:"Peak bend in degrees",format:v=>v+"°"}),"Higher is better. Estimated from the brace sensors."),
    card(`Pace · ${side} knee`,"Seconds per knee extension",lineChart({series:[{name:"Knee extension",cls:"seated_knee_extension",values:points.map(p=>({x:x(p),y:p.seated_knee_extension.pace_s}))}],
      refs:[{y:ref.healthy.seated_knee_extension_pace_s,label:"Healthy",cls:"healthy"},{y:ref.severe.seated_knee_extension_pace_s,label:"Severe",cls:"severe"}],
      yLabel:"Seconds per knee extension",format:v=>v+" s"}),"Lower is better."));
}
async function loadProgress(id) {
  const progress = await api("/v1/patients/"+id+"/progress");
  scoreBySession = Object.fromEntries(progress.points.map(p => [p.session_id, p]));
  return progress;
}

/* ---------- Patient home ---------- */
async function showPatientHome() {
  showView("#home-view"); setHeading("Overview","My recovery","How your knee is doing, session by session.");
  $("#patient-overview").hidden = false; $("#upload-panel").hidden = false;
  const progress = await loadProgress(patientId);
  await loadHistory();
  const latest = progress.points.at(-1);
  $("#hero-score").replaceChildren(ring(latest?.score ?? null,{tone:statusTone[latest?.status] || "muted"}));
  const actions = $("#hero-actions"); actions.replaceChildren();
  if (latest) {
    $("#hero-title").textContent = statusText[latest.status];
    const previous = progress.points.at(-2);
    const change = previous && latest.score !== null && previous.score !== null ? latest.score - previous.score : null;
    $("#hero-text").textContent = `Last session ${shortDate(latest.recorded_at || latest.created_at)}` +
      (change === null ? "." : change > 0 ? ` · up ${change} points since the session before. Well done!` :
        change < 0 ? ` · down ${-change} points since the session before. Take it steady.` : " · same as last time.");
    const link = node("a","See latest session","button-link primary"); link.href = "/sessions/" + latest.session_id; actions.append(link);
    for (const flag of progress.flags) actions.append(chip(flag, goodFlags.has(flag) ? "good" : "attention"));
  }
  trendCards(progress, $("#patient-trends"));
}

/* ---------- Therapist caseload ---------- */
// A-Z with numbers in order ("Demo patient 2" before "Demo patient 10"); ties keep a stable order by id.
const byName = (a, b) => a.display_name.localeCompare(b.display_name, "en", {numeric:true, sensitivity:"base"}) || a.patient_id.localeCompare(b.patient_id);
// Which patients are hidden is a per-browser view preference, so it lives in localStorage (may be unavailable).
const hiddenKey = () => "knee:hidden_patients:" + actor.user_id;
function loadHidden() {
  try { return new Set(JSON.parse(localStorage.getItem(hiddenKey()) || "[]")); } catch { return new Set(); }
}
function saveHidden() {
  try { localStorage.setItem(hiddenKey(), JSON.stringify([...hiddenPatients])); } catch { /* view preference only */ }
}
function renderPatientFilter() {
  const list = $("#patient-filter-list"); list.replaceChildren();
  for (const patient of patientItems) {
    const box = node("input"); box.type = "checkbox"; box.checked = !hiddenPatients.has(patient.patient_id);
    box.addEventListener("change", () => {
      if (box.checked) hiddenPatients.delete(patient.patient_id); else hiddenPatients.add(patient.patient_id);
      saveHidden(); renderPatients(patientProgress);
    });
    const label = el("label","check",[box, node("span", patient.display_name)]);
    list.append(label);
  }
  const shown = patientItems.filter(p => !hiddenPatients.has(p.patient_id)).length;
  $("#patient-filter-label").textContent = shown === patientItems.length ? "Show: all patients" : `Show: ${shown} of ${patientItems.length}`;
}
function setAllPatients(visible) {
  hiddenPatients = visible ? new Set() : new Set(patientItems.map(p => p.patient_id));
  saveHidden(); renderPatients(patientProgress);
}
function renderPatients(progressById = {}) {
  const holder = $("#patients"); holder.replaceChildren();
  patientItems.sort(byName);
  const shownItems = patientItems.filter(p => !hiddenPatients.has(p.patient_id));
  $("#patient-filter").hidden = !patientItems.length;
  renderPatientFilter();
  if(!patientItems.length) holder.append(el("div","empty",[node("p","No patients are assigned to you yet.","muted")]));
  else if(!shownItems.length) holder.append(el("div","empty",[node("p","No patients selected. Use “Show” to choose which patients to see.","muted")]));
  let attention = 0, improving = 0, sessions = 0;
  for(const patient of shownItems) {
    const progress = progressById[patient.patient_id], latest = progress?.points.at(-1);
    sessions += progress?.points.length || 0;
    if (latest?.status === "needs_attention") attention++;
    if (progress?.flags.some(f => goodFlags.has(f))) improving++;
    const card = node("a", undefined, "patient-card"); card.href = "/patients/" + patient.patient_id;
    card.setAttribute("aria-label", patient.display_name);
    const top = el("div","patient-top",[node("span",initials(patient.display_name),"avatar"),
      el("div","",[node("strong",patient.display_name),node("span",latest ? "Last session " + shortDate(latest.recorded_at || latest.created_at) : "No analysed sessions","fine")]),
      node("span", latest?.score ?? "–", "mini-score " + (statusTone[latest?.status] || "muted"))]);
    const flags = el("div","flag-row",(progress?.flags || []).map(f => chip(f, goodFlags.has(f) ? "good" : "attention")));
    if (latest) flags.prepend(chip(statusText[latest.status], statusTone[latest.status]));
    card.append(top, sparkline(progress?.points.map(p => p.score) || []), flags);
    holder.append(card);
  }
  const hiddenCount = patientItems.length - shownItems.length;
  $("#caseload-kpis").replaceChildren(kpi("Patients", shownItems.length, "", hiddenCount ? `${hiddenCount} hidden` : ""), kpi("Need attention", attention, attention ? "attention" : ""),
    kpi("Improving", improving, improving ? "good" : ""), kpi("Analysed sessions", sessions));
  $("#more-patients").hidden = !patientCursor;
}
function kpi(label, value, tone = "", note = "") {
  return el("div","kpi " + tone,[node("span",label,"kpi-label"),node("strong",String(value)),note ? node("span",note,"fine") : ""]);
}
async function loadPatients(append=false) {
  // Largest page the API allows, so the A-Z order and the filter cover the whole caseload in one go.
  const page = await api("/v1/patients?limit=100"+(append && patientCursor ? "&cursor="+encodeURIComponent(patientCursor) : ""));
  patientItems = append ? patientItems.concat(page.items) : page.items; patientCursor=page.next_cursor;
  if (!append) hiddenPatients = loadHidden();
  const entries = await Promise.all(patientItems.map(p => api("/v1/patients/"+p.patient_id+"/progress").then(r => [p.patient_id, r]).catch(() => [p.patient_id, null])));
  patientProgress = Object.fromEntries(entries);
  renderPatients(patientProgress);
}
async function showCaseload() {
  showView("#home-view"); setHeading("Caseload","Assigned patients","Latest recovery score, trend and flags for each patient.");
  $("#patients-panel").hidden = false; await loadPatients();
}
async function showPatient(id) {
  showView("#patient-view");
  if (!patientItems.length) await loadPatients().catch(() => {});
  const name = patientItems.find(p => p.patient_id === id)?.display_name || "Patient";
  setHeading("Patient", name, "Trends for the knee that needs most work, and every recording.");
  patientId = id;
  const progress = await loadProgress(id);
  const points = progress.points, latest = points.at(-1), previous = points.at(-2);
  const change = latest && previous && latest.score !== null && previous.score !== null ? latest.score - previous.score : null;
  $("#patient-kpis").replaceChildren(
    kpi("Latest score", latest?.score ?? "–", statusTone[latest?.status] || "", latest ? statusText[latest.status] : ""),
    kpi("Change", change === null ? "–" : (change > 0 ? "+" : "") + change, change > 0 ? "good" : change < 0 ? "attention" : "", "since previous session"),
    kpi("Sessions analysed", points.length),
    kpi("Tracked knee", progress.tracked_side === "L" ? "Left" : "Right", "", "lowest average score"));
  $("#patient-flags").replaceChildren(...progress.flags.map(f => chip(f, goodFlags.has(f) ? "good" : "attention")));
  trendCards(progress, $("#patient-charts"));
  historyItems = []; historyCursor = null;
  await loadHistory(false, "#patient-sessions");
}

/* ---------- Session detail ---------- */
function schedulePoll() {
  clearTimeout(pollTimer);
  if(document.hidden || !currentSession || terminal.includes(currentSession.status)) return;
  const delay = ["verifying","processing"].includes(currentSession.status) ? Math.min(10000,2000 + (currentSession.pollCount || 0)*500) : 10000;
  pollTimer=setTimeout(()=>refreshDetail(true),delay);
}
function renderDetail(session) {
  const changed = currentSession?.id !== session.id;
  const pollCount = (currentSession?.pollCount || 0) + 1;
  currentSession={...session,pollCount};
  showView("#detail-view");
  const owner = actor.patient_id === session.owner_patient_id ? actor.display_name :
    patientItems.find(p=>p.patient_id===session.owner_patient_id)?.display_name || "Patient";
  setHeading("Session", session.recorded_at ? when(session.recorded_at) : "Recording uploaded " + when(session.created_at), owner);
  $("#back-link").href = actor.role === "patient" ? "/" : "/patients/" + session.owner_patient_id;
  $("#back-link").textContent = actor.role === "patient" ? "← My recovery" : "← " + owner;
  $("#detail-title").textContent=labels[session.status] || session.status;
  $("#session-owner").textContent="Patient: "+owner+" · Session "+session.id;
  $("#detail-context").textContent=when(session.recorded_at)+" · Created "+when(session.created_at);
  const details = session.error?.details || {};
  $("#detail-error").textContent=session.error ? session.error.message+
    (details.side ? " Side: "+details.side+"." : "")+(details.column ? " Channel: "+details.column+"." : "")+
    (details.record ? " Record: "+details.record+"." : "")+" Reference: "+session.error.request_id : "";
  $("#retry-panel").hidden = !session.can_retry_upload || actor.role !== "patient";
  $("#results-panel").hidden = session.status !== "ready";
  if(changed) clearDownload();
  if(session.status === "ready") {
    const summary=session.summary;
    $("#outcome").textContent=labels[summary.outcome];
    $("#applicability").textContent=summary.applicability;
    const counts=$("#quality-counts"); counts.replaceChildren();
    for(const [title,value] of [["None detected segments",summary.none_detected_segment_count],
      ["Uncertain segments",summary.uncertain_segment_count],["Background windows",summary.background_segment_count],
      ["Excluded intervals",summary.excluded_interval_count]]) {
      const metric=node("div",undefined,"metric"); metric.append(node("strong",fmt(value)),node("span",title)); counts.append(metric);
    }
    $("#summary-groups").replaceChildren(summary.groups.length ? table(
      ["Side","Exercise","Repetitions","Summed movement time","Peak flexion · mean (min–max)","Estimates"],
      summary.groups.map(group=>[group.side,labels[group.exercise],fmt(group.repetition_count),fmt(group.summed_movement_time_s)+" s",
        group.flexion.count ? fmt(group.flexion.mean_deg)+"° ("+fmt(group.flexion.min_deg)+"–"+fmt(group.flexion.max_deg)+"°)" : "Abstained",
        fmt(group.flexion.count)])) : node("p","No confident supported-exercise repetition candidates. See the diagnostic segments below.","muted"));
    $("#versions").textContent="Model: "+session.model_bundle_version+" · Preprocessing: "+session.processing_version+
      " · Features: "+session.feature_schema_version+" · Target: "+session.regression_target+
      " · Discarded samples: "+summary.discarded_sample_count+".";
    const holder=$("#warnings"); holder.replaceChildren();
    if(!session.warnings.length) holder.append(node("p","No session-level quality warnings.","fine"));
    for(const item of session.warnings) holder.append(node("p",item.code+": "+item.message+(item.count === null ? "" : " ("+item.count+")"),"fine"));
    if (insightsLoadedFor !== session.id) loadInsights(session.id).catch(report);
  }
  schedulePoll();
}
function exerciseCard(item) {
  const info = exerciseInfo[item.exercise];
  const card = el("article","card exercise-card " + item.exercise);
  const img = node("img"); img.src = info.image; img.alt = labels[item.exercise] + " exercise"; img.loading = "lazy";
  const repsShare = Math.min(100, Math.round(item.reps / item.plan_reps * 100));
  const bar = el("div","bar",[el("span","bar-fill " + item.exercise)]); bar.firstChild.style.width = repsShare + "%";
  const head = el("div","exercise-head",[el("div","",[node("p","Exercise","eyebrow"),node("h3",labels[item.exercise])]),
    el("div","reps",[node("strong",String(item.reps)),node("span"," / " + item.plan_reps + " reps","fine")])]);
  const sides = el("div","side-row",["L","R"].map(side => el("div","side-pill " + side,[
    node("span",side === "L" ? "Left" : "Right","fine"),
    node("strong",item.sides[side].reps + " / " + item.plan_reps / 2 + " reps"),node("span",item.sides[side].pace_s ? fmt(item.sides[side].pace_s) + " s each" : "—","fine")])));
  card.append(el("div","exercise-img",[img]), head, bar, node("p", info.how, "fine how"), sides);
  if (item.pace_scored) {
    card.append(node("p","Pace per repetition","label"),
      paceScale({reference:item.pace_reference_s, left:item.sides.L.pace_s, right:item.sides.R.pace_s}));
  } else {
    card.append(node("p","Both legs move together in a sit-to-stand, but each brace is counted on its own, so the left and right counts can differ when a brace misses a repetition. Sit-to-stand pace does not change with recovery, so it is shown but not scored.","fine note"));
  }
  if (item.exercise === "heel_slide") {
    const gauges = el("div","gauge-row",["L","R"].map(side => el("div","gauge-box",[bendGauge(item.sides[side].peak_bend_deg,item.bend_reference_deg),
      node("span",(side === "L" ? "Left" : "Right") + " knee","fine")])));
    card.append(node("p","Peak bend (green band = typical healthy range)","label"), gauges);
  }
  return card;
}
async function loadInsights(id) {
  const insight = await api("/v1/sessions/"+id+"/insights");
  insightsLoadedFor = id;
  $("#insight-panel").hidden = false;
  $("#detail-score").replaceChildren(ring(insight.score,{tone:statusTone[insight.status]}));
  const sideName = insight.focus_side === "L" ? "left" : "right";
  $("#detail-status").textContent = statusText[insight.status] + (insight.focus_side ?
    (actor.role === "patient" ? " · focus on your " + sideName + " knee" : " · " + sideName + " knee affected") : "");
  $("#status-card").classList.add("compact");
  $("#feedback").replaceChildren(...insight.feedback.map(item => el("li","tone-" + item.tone,[node("span",item.tone === "good" ? "✓" : item.tone === "attention" ? "!" : "i","tone-icon"),node("span",item.text)])));
  $("#exercise-cards").replaceChildren(...insight.exercises.map(exerciseCard));
  $("#timeline").replaceChildren(timeline(insight.timeline));
}
function renderSegments() {
  $("#segments").replaceChildren(segmentItems.length ? table(
    ["Side / segment","Kind","Exercise","Interval","Peak flexion","Target source / notes"],
    segmentItems.map(row=>[row.side+" · "+row.segment_id,labels[row.segment_kind],
      row.exercise.status === "abstained" ? "Uncertain" : labels[row.exercise.label],
      fmt(row.start_s)+"–"+fmt(row.end_s)+" s",
      row.flexion.status === "predicted" ? fmt(row.flexion.value_deg)+"°" : "Abstained",
      row.flexion.target_provenance+(row.warnings.length ? " · "+row.warnings.map(w=>w.code).join(", ") : "")])) :
    node("p","No eligible segments under the approved policy.","muted"));
  $("#more-segments").hidden=!segmentCursor;
}
async function loadSegments(append=false) {
  const page=await api("/v1/sessions/"+currentSession.id+"/segments"+(append && segmentCursor ? "?cursor="+encodeURIComponent(segmentCursor) : ""));
  segmentItems=append ? segmentItems.concat(page.items) : page.items; segmentCursor=page.next_cursor; renderSegments();
}
async function refreshDetail(recover=false) {
  clearError();
  const id=currentSession?.id || location.pathname.split("/")[2];
  try {
    const session=recover ? await statusWithRecovery(id) : await api("/v1/sessions/"+id);
    const firstReady=session.status === "ready" && currentSession?.status !== "ready";
    renderDetail(session);
    if(firstReady) await loadSegments(false);
  } catch(error) {clearTimeout(pollTimer); report(error); $("#detail-context").textContent="Status unavailable. Previously loaded information is retained; use Check status.";}
}
async function retryUpload() {
  clearError(); $("#retry-upload").disabled=true;
  try {
    const fresh=await statusWithRecovery(currentSession.id); renderDetail(fresh);
    if(!fresh.can_retry_upload) throw new Error("The server is not ready for a retry. Check status before another attempt.");
    const file=$("#retry-file").files[0] || selectedFile; checkFile(file);
    $("#detail-context").textContent="Preparing file · checking original size and SHA-256…";
    if(file.size !== fresh.expected_file.size_bytes || await hashBlob(file) !== fresh.expected_file.sha256)
      throw new Error("This is a different file. Reselect the original or create a new session.");
    await uploadBytes(fresh,file);
  } catch(error) {report(error);}
  finally {$("#retry-upload").disabled=false; $("#retry-state").textContent=""; await refreshDetail(true);}
}
async function verifyDownload() {
  clearDownload(); $("#verify-download").disabled=true;
  try {
    const metadata=await api("/v1/files/"+currentSession.files[0].id);
    const response=await fetch(metadata.download_path,{credentials:"same-origin",cache:"no-store"});
    if(!response.ok || !response.headers.get("Content-Type")?.toLowerCase().startsWith("text/csv")) throw new Error("Download incomplete — retry. Authentication or network response was invalid.");
    const chunks=[]; let received=0;
    if(!response.body?.getReader) throw new Error("This browser cannot verify a bounded streaming download.");
    const reader=response.body.getReader();
    while(true) {
      const {done,value}=await reader.read(); if(done) break;
      received+=value.length;
      if(received>metadata.size_bytes || received>capabilities.max_result_size_bytes) {await reader.cancel();throw new Error("Download incomplete — retry. Size exceeds metadata.");}
      chunks.push(value);
    }
    const blob=new Blob(chunks,{type:"text/csv;charset=utf-8"});
    if(received!==metadata.size_bytes || await hashBlob(blob)!==metadata.sha256) throw new Error("Download incomplete — retry. Length or SHA-256 did not match.");
    verifiedURL=URL.createObjectURL(blob); $("#save-download").hidden=false;
    $("#download-state").textContent="Ready to save · length and SHA-256 verified.";
  } catch(error) {clearDownload(); $("#download-state").textContent=message(error);}
  finally {$("#verify-download").disabled=false;}
}

/* ---------- Monitoring ---------- */
const monitor = {latency: [], traffic: [], lastTotal: null};
function pct(value) { return (Math.round(value * 1000) / 10) + "%"; }
function uptime(seconds) {
  const h = Math.floor(seconds / 3600), m = Math.floor(seconds % 3600 / 60);
  return h ? `${h} h ${m} min` : `${m} min ${Math.floor(seconds % 60)} s`;
}
async function pollMetrics() {
  clearTimeout(monitorTimer);
  try {
    const data = await api("/v1/metrics");
    renderMetrics(data);
    $("#live-dot").className = "live-dot on";
  } catch (error) {
    $("#live-dot").className = "live-dot";
    if (error.status === 403) {
      $("#monitor-updated").textContent = "Monitoring is for physiotherapists and operators.";
      $("#auto-refresh").checked = false; return;
    }
    report(error);
  }
  if ($("#auto-refresh").checked && !document.hidden) monitorTimer = setTimeout(pollMetrics, 5000);
}
function renderMetrics(data) {
  const r = data.requests, j = data.jobs, m = data.model;
  const stamp = new Date(data.generated_at);
  const label = stamp.toISOString().slice(11,19);
  monitor.latency.push({x: label, y: r.latency_ms.p95 ?? 0}); if (monitor.latency.length > 60) monitor.latency.shift();
  const delta = monitor.lastTotal === null ? 0 : Math.max(0, r.total - monitor.lastTotal); monitor.lastTotal = r.total;
  monitor.traffic.push({x: label, y: delta}); if (monitor.traffic.length > 60) monitor.traffic.shift();
  $("#monitor-updated").textContent = "Updated " + when(data.generated_at) + " UTC";
  $("#monitor-kpis").replaceChildren(
    kpi("Model", m.analysis_ready ? "Ready" : "Unavailable", m.analysis_ready ? "good" : "attention", m.model_bundle_version ? "Approved release " + m.model_bundle_version : m.unavailable_reasons.join(", ")),
    kpi("Uptime", uptime(r.uptime_seconds)),
    kpi("Requests", r.total, "", "since start"),
    kpi("Server errors", pct(r.server_error_rate), r.server_error_rate > 0.01 ? "attention" : "good", (r.by_status_class["5xx"] || 0) + " responses"),
    kpi("Response time", fmt(r.latency_ms.p50) + " / " + fmt(r.latency_ms.p95) + " ms", (r.latency_ms.p95 || 0) > 1000 ? "attention" : "good", "typical / slowest 5% · max " + fmt(r.latency_ms.max) + " ms"),
    kpi("Failed analyses", pct(j.failure_rate), j.failure_rate > 0 ? "attention" : "good", j.finished + " finished · " + j.queue_depth + " waiting"));
  if (data.behaviour) $("#behaviour-card").replaceChildren(...behaviourCard(data.behaviour));
  $("#latency-chart").replaceChildren(areaChart(monitor.latency,{cls:"latency",unit:"ms"}));
  $("#traffic-chart").replaceChildren(areaChart(monitor.traffic,{cls:"traffic",unit:"requests"}));
  const classes = ["2xx","3xx","4xx","5xx"], total = Math.max(1, classes.reduce((s,c) => s + (r.by_status_class[c] || 0), 0));
  const stack = el("div","stack",classes.map(c => { const part = el("span","stack-part s" + c[0]); part.style.width = (r.by_status_class[c] || 0) / total * 100 + "%"; part.title = c; return part; }));
  const legend = el("div","stack-legend",classes.map(c => el("span","key s" + c[0],[node("span",`${c} · ${r.by_status_class[c] || 0}`)])));
  $("#status-mix").replaceChildren(stack, legend, node("p","4xx includes refused access (for example a patient opening this page) and wrong passwords; only 5xx are server faults.","fine"));
  const states = Object.entries(j.sessions_by_status).map(([k,v]) => chip(`${labels[k] || k}: ${v}`, k === "ready" ? "good" : ["failed","rejected"].includes(k) ? "attention" : "info"));
  $("#model-card").replaceChildren(
    el("dl","facts",[node("dt","Model release"),node("dd",m.model_bundle_version || "none"),node("dt","Analysis"),node("dd",m.analysis_ready ? "Accepting new recordings" : "Paused: " + m.unavailable_reasons.join(", ")),
      node("dt","Queue"),node("dd",`${j.queue_depth} waiting · ${j.running} running`),node("dt","Queue wait p50 / p95"),node("dd",`${fmt(j.queue_wait_seconds.p50)} / ${fmt(j.queue_wait_seconds.p95)} s`)]),
    el("div","flag-row",states));
  const maxCount = Math.max(1, ...r.by_route.map(x => x.count));
  $("#route-table").replaceChildren(table(["Method","Route","Status","Count",""], [...r.by_route].sort((a,b) => b.count - a.count).map(x => {
    const bar = el("div","bar slim",[el("span","bar-fill s" + String(x.status)[0])]); bar.firstChild.style.width = x.count / maxCount * 100 + "%";
    return [node("span",x.method,"method"),node("code",x.route),chip(String(x.status), x.status >= 500 ? "attention" : x.status >= 400 ? "info" : "good"),String(x.count),bar];
  })));
}
/* Model behaviour: no correct answers exist in daily use, so watch how the model answers instead. */
const UNSURE_RISE_ACT = 0.05;  // same rule as the drift check's "Unsure" light
const MIX_ORDER = ["heel_slide", "seated_knee_extension", "sit_to_stand", "none_detected"];
const mixLabels = {...labels, none_detected: "No exercise (rest, walking)"};
function behaviourCard(b) {
  if (!b.segments) return [node("p", "No analysed sessions yet: upload a recording to see how the model answers.", "fine")];
  const rate = b.uncertain_rate, ref = b.reference_uncertain_rate;
  const high = ref !== null && rate > ref + UNSURE_RISE_ACT;
  const stat = el("div", "behaviour-stat " + (ref === null ? "" : high ? "attention" : "good"), [
    node("span", "Uncertain answers", "kpi-label"), node("strong", pct(rate)),
    node("span", `of ${b.segments} movements in the last ${b.sessions} ${b.sessions === 1 ? "analysis" : "analyses"}`, "fine")]);
  if (ref !== null) stat.append(el("div", "behaviour-compare", [node("span", "On held-out test recordings: " + pct(ref), "fine"),
    chip(high ? "Higher than in testing: check brace fit and recording steps" : "In line with testing", high ? "attention" : "good")]));
  const answered = Object.values(b.exercise_mix).reduce((s, n) => s + n, 0) || 1;
  const rows = MIX_ORDER.filter(k => k in b.exercise_mix).map(k => {
    const bar = el("div", "bar", [el("span", "bar-fill " + k)]); bar.firstChild.style.width = b.exercise_mix[k] / answered * 100 + "%";
    return el("div", "mix-row", [node("span", mixLabels[k] || k), bar, node("span", pct(b.exercise_mix[k] / answered), "fine")]);
  });
  const mix = el("div", "behaviour-mix", [node("span", "What it recognised", "kpi-label"), ...rows]);
  return [el("div", "behaviour", [stat, mix]),
    node("p", "In daily use nobody tells the app the right answer, so we watch how the model answers. More \"uncertain\" answers than in testing is an early sign of unfamiliar data.", "fine behaviour-note")];
}
/* ---------- Data drift (Monitoring: real uploads; Drift scenarios: SIMULATED examples) ---------- */
const driftTone = {"Stable": "good", "Changing": "info", "Drift Detected": "attention"};
const driftIcon = {"Stable": "🟢", "Changing": "🟡", "Drift Detected": "🔴"};
/* The six checks, in report order: short label, what each catches, and the plain cause and first action. */
const DRIFT_CHECKS = [
  {key: "features", icon: "📏", label: "Measurements", catches: "brace fit, new patients", cause: "signal measurements shifted", action: "Check brace fit; if it persists, collect new data, retrain and re-approve"},
  {key: "domain", icon: "🧩", label: "Old vs new", catches: "many small changes adding up", tile: "Can the model tell new vs old data?", cause: "old and new recordings look different", action: "Plan new data collection and retraining"},
  {key: "classes", icon: "🏃", label: "Exercise mix", catches: "programme change, mislabelling", cause: "exercise mix changed", action: "Ask the therapists whether the programme changed"},
  {key: "uncertain", icon: "❓", label: "Unsure", catches: "noisy or unfamiliar data", cause: "model unsure more often", action: "Check brace fit and recording steps"},
  {key: "sensors", icon: "🧵", label: "Sensors", catches: "brace wear", cause: "sensor creep (brace wear)", action: "Re-calibrate or replace the brace"},
  {key: "rejections", icon: "🚫", label: "Rejected", catches: "app or firmware faults", cause: "more uploads rejected", action: "Check the phone app and recording steps"},
];
/* The checks in three groups along the data's path; each card's lights sit in the same three columns. */
const CHECK_GROUPS = [["🧵 Brace & recording", ["sensors", "rejections"]], ["📏 Model input", ["features", "domain"]], ["🤖 Model output", ["uncertain", "classes"]]];
const STRIP_ORDER = ["sensors", "features", "uncertain", "rejections", "domain", "classes"];
/* Specific causes first: they explain the general ones (e.g. sensor creep is why the measurements shifted). */
const SPECIFIC = ["sensors", "uncertain", "rejections", "classes", "features", "domain"];
const VERDICTS = [
  ["Stable", "No real change", "Nothing to do"],
  ["Changing", "Small real change", "Keep watching next week"],
  ["Drift Detected", "A change that matters", "Act: fix the cause; retrain and re-approve if needed"],
];
function checkInfo(check, index) { return DRIFT_CHECKS.find(c => c.key === check.key) || DRIFT_CHECKS[index] || {icon: "•", label: check.name}; }
async function driftReports() { return (await api("/v1/drift")).reports; }
function driftMessage(box, error) {
  box.replaceChildren(node("p", error?.status === 403 ? "Drift reports are for physiotherapists and operators." : "Drift reports could not be loaded.", "fine"));
}
function verdictChip(verdict) { return chip(`${driftIcon[verdict] || ""} ${verdict}`.trim(), driftTone[verdict] || ""); }
/* Six labelled lights, one per check: the same picture on every report. */
function checkStrip(r, keyCheck) {
  const lights = r.checks.map((c, i) => ({c, info: checkInfo(c, i)}))
    .sort((a, b) => STRIP_ORDER.indexOf(a.info.key) - STRIP_ORDER.indexOf(b.info.key));
  return el("div", "check-strip", lights.map(({c, info}) => {
    const light = el("span", "check-light " + (driftTone[c.level] || "") + (info.key === keyCheck ? " deciding" : ""), [node("span", info.icon, "check-icon"), node("span", info.label)]);
    light.title = `${c.name}: ${c.level}. ${c.headline}`; return light;
  }));
}
/* The one light that tells the faults apart, and what it means. Specific checks first; moved data with healthy sensors points at the patients. */
function tellTale(alerts, checks, r) {
  const flagged = new Set(alerts.map(a => a.info.key));
  // Wear makes resting resistance creep UP; a fall in creep comes from how people move, not from the brace.
  const wear = flagged.has("sensors") && !(r.sensor_creep_change < 0);
  if (wear) return {key: "sensors", text: "Sensors creeping → worn brace"};
  if (flagged.has("uncertain")) return {key: "uncertain", text: "Model unsure more often → noisy signal"};
  if (flagged.has("rejections")) return {key: "rejections", text: "More uploads rejected → recording problem"};
  if (flagged.has("features") || flagged.has("domain"))
    return {key: flagged.has("features") ? "features" : "domain", text: "Data moved, brace fine → different patients"};
  if (flagged.has("classes")) return {key: "classes", text: "Only the exercise mix changed → new programme?"};
  return null;
}
function driftCard(r, compact = false) {
  const alerts = r.checks.map((c, i) => ({...c, info: checkInfo(c, i)})).filter(c => c.level !== "Stable")
    .sort((a, b) => (a.level === "Drift Detected" ? 0 : 1) - (b.level === "Drift Detected" ? 0 : 1) || SPECIFIC.indexOf(a.info.key) - SPECIFIC.indexOf(b.info.key));
  const sign = r.verdict === "Not enough data" ? null : tellTale(alerts, r.checks, r);
  const parts = [el("div", "drift-head", [node("strong", r.title), verdictChip(r.verdict)])];
  if (r.note) parts.push(node("p", r.note, "drift-note"));
  parts.push(checkStrip(r, sign?.key));
  if (r.verdict === "Not enough data") parts.push(node("p", "Needs at least 5 recordings on each side.", "drift-line"));
  else if (!alerts.length) parts.push(node("p", "All six checks stable · no action needed", "drift-line ok"));
  else {
    if (sign) parts.push(el("p", "drift-tell", [node("b", "Tell-tale sign "), node("span", sign.text)]));
    else parts.push(el("p", "drift-line", [node("b", "Cause "), node("span", alerts.slice(0, 2).map(a => a.info.cause || a.name).join(" · "))]));
    const lead = alerts.find(a => a.info.key === sign?.key) || alerts[0];
    if (!compact) parts.push(el("p", "drift-line", [node("b", "Action "), node("span", lead.info.action || lead.action || "")]));
  }
  // Real uploads: say when and on how much data; the simulated examples only need their full report.
  const foot = r.demo ? [] : [node("span", (r.generated_at ? "Checked " + when(r.generated_at) + " UTC · " : "") + `${r.reference.recordings} reference → ${r.current.recordings} new recordings`, "fine")];
  if (r.has_report) {
    const link = node("a", "Full report ↗", "text-link");
    link.href = "/monitoring/drift/" + encodeURIComponent(r.name); link.target = "_blank"; link.rel = "noopener";
    foot.push(link);
  }
  parts.push(el("div", "drift-foot", foot));
  return el("article", "drift-card " + (driftTone[r.verdict] || ""), parts);
}
async function loadDrift() {
  const box = $("#drift-reports");
  try {
    const reports = (await driftReports()).filter(r => !r.demo);
    box.replaceChildren(reports.length ? el("div", "drift-grid", reports.map(r => driftCard(r))) :
      node("p", "No report on real uploads yet: the operator runs the drift check (ops/README.md, section 4).", "fine"));
  } catch (error) { driftMessage(box, error); }
}
/* Static explainer: how it works, what the six checks catch, what each verdict means. */
function driftExplainer() {
  const flow = [["📂", "Two sets", "reference (never trained on) + new recordings"], ["⚙️", "Same processing", "reps · 22 measurements · model answers"],
    ["🔍", "Six checks", "a change counts only if it beats chance and is big enough"], ["🚦", "Verdict", "Stable · Changing · Drift Detected"]];
  const steps = el("div", "flow", flow.flatMap(([icon, title, text], i) => {
    const box = el("div", "flow-step", [node("span", icon, "flow-icon"), node("strong", title), node("span", text, "fine")]);
    return i ? [node("span", "→", "flow-arrow"), box] : [box];
  }));
  const tile = c => el("div", "check-tile", [node("span", c.icon, "check-icon"),
    el("div", "", [node("strong", c.label), node("span", c.tile || "catches " + c.catches, "fine")])]);
  const tiles = el("div", "check-groups", CHECK_GROUPS.map(([title, keys]) => el("div", "check-group",
    [node("strong", title, "check-group-title"), ...keys.map(key => tile(DRIFT_CHECKS.find(c => c.key === key)))])));
  const verdicts = el("div", "verdict-table", VERDICTS.map(([v, meaning, todo]) => el("div", "verdict-col " + driftTone[v],
    [verdictChip(v), node("span", meaning), el("span", "verdict-todo", [node("b", "→ "), node("span", todo)])])));
  return el("section", "card", [el("div", "section-heading", [el("div", "", [node("p", "Method", "eyebrow"), node("h2", "How drift is detected")])]),
    steps, node("h3", "The six checks", "drift-subhead"), tiles, node("h3", "What each verdict means", "drift-subhead"), verdicts]);
}
function driftTimeline(name, reports) {
  const detail = el("div", "drift-detail");
  const steps = reports.map((r, index) => {
    const step = el("button", "drift-step " + (driftTone[r.verdict] || ""), [node("strong", r.period || r.title), node("span", `${driftIcon[r.verdict] || ""} ${r.verdict}`.trim())]);
    step.type = "button"; step.title = r.verdict; step.setAttribute("aria-pressed", "false");
    step.addEventListener("click", () => select(index));
    return step;
  });
  function select(index) {
    steps.forEach((step, i) => step.setAttribute("aria-pressed", String(i === index)));
    detail.replaceChildren(driftCard(reports[index]));
  }
  const firstAlert = reports.findIndex(r => r.verdict === "Drift Detected");
  select(firstAlert >= 0 ? firstAlert : reports.length - 1);
  return el("section", "card", [el("div", "section-heading", [el("div", "", [node("p", "Drift over time", "eyebrow"), node("h2", "Weekly check: a brace wearing out")])]),
    ...timelineStory(reports), node("p", "Click a week.", "fine"), el("div", "drift-steps", steps), detail]);
}
/* One-line story read from the reports: which week warned first, which week the alert fired, which week it recovered. */
function timelineStory(reports) {
  const name = r => r.period || r.title;
  const flaggedKeys = r => r.checks.map((c, i) => c.level !== "Stable" ? checkInfo(c, i).key : null).filter(Boolean);
  const first = reports.findIndex(r => r.verdict !== "Stable");
  if (first < 0) return [];
  const lines = [];
  const early = reports[first];
  if (early.verdict === "Changing" && flaggedKeys(early).every(k => k === "sensors"))
    lines.push(el("li", "", [node("b", name(early) + ": early warning. "), node("span", "Only the sensor check is amber; the model's inputs have not moved yet.")]));
  const alert = reports.findIndex(r => r.verdict === "Drift Detected");
  if (alert >= 0) lines.push(el("li", "", [node("b", name(reports[alert]) + ": drift detected. "), node("span", "Act now: re-calibrate or replace the brace.")]));
  const after = alert >= 0 ? reports.slice(alert + 1).find(r => r.verdict === "Stable") : null;
  if (after) lines.push(el("li", "", [node("b", name(after) + ": back to Stable. "), node("span", "The brace was replaced after the alert.")]));
  return lines.length ? [el("ul", "drift-story", lines)] : [];
}
async function loadScenarios() {
  const box = $("#scenario-reports");
  const explainer = driftExplainer();
  try {
    const reports = (await driftReports()).filter(r => r.demo);
    const series = new Map(), single = [];
    for (const r of reports) {
      if (r.series) { if (!series.has(r.series)) series.set(r.series, []); series.get(r.series).push(r); }
      else single.push(r);
    }
    const parts = [explainer, ...[...series].map(([name, list]) => driftTimeline(name, list))];
    if (single.length) parts.push(scenarioSection(single));
    if (!reports.length) parts.push(node("p", "No simulated examples published: run ops/drift_demo.py.", "fine"));
    box.replaceChildren(...parts);
  } catch (error) { box.replaceChildren(explainer); driftMessage(box.appendChild(el("div")), error); }
}
/* Scenario cards in three rows: the control, brace problems, model problems. Reports without a group keep one grid. */
const SCENARIO_GROUPS = [
  ["control", "Control", "Nothing wrong: the alarm stays quiet."],
  ["brace", "Brace problems", "Damaged signal → fix the brace."],
  ["model", "Model problems", "Brace fine, patients differ → the model's answers get worse."],
];
function scenarioSection(reports) {
  const heading = el("div", "section-heading", [el("div", "", [node("p", "Different faults, different lights", "eyebrow"), node("h2", "What went wrong: the brace or the model?")])]);
  const intro = node("p", "Five test cases, same six checks. The outlined light points to the cause.", "drift-intro");
  const grouped = SCENARIO_GROUPS.map(([key, title, hint]) => [title, hint, reports.filter(r => r.group === key)]).filter(([, , list]) => list.length);
  const rest = reports.filter(r => !SCENARIO_GROUPS.some(([key]) => key === r.group));
  const rows = grouped.flatMap(([title, hint, list]) => [el("div", "scenario-group", [node("h3", title, "drift-subhead"), node("p", hint, "fine")]),
    el("div", "drift-grid pairs", list.map(r => driftCard(r, true)))]);
  if (rest.length) rows.push(el("div", "drift-grid pairs", rest.map(r => driftCard(r, true))));
  return el("section", "card", [heading, intro, ...rows]);
}
function showScenarios() {
  showView("#drift-view"); setHeading("Operations", "Drift scenarios", "How the drift check works, with simulated examples.");
  loadScenarios();
}
function showMonitoring() {
  showView("#monitoring-view"); setHeading("Operations","Monitoring","Three questions, answered live: is the service healthy, is the model behaving, and is new data still what it expects?");
  pollMetrics(); loadDrift();
}

/* ---------- Start ---------- */
async function start() {
  actor=await api("/v1/me"); capabilities=await api("/v1/capabilities"); patientId=actor.patient_id;
  $("#identity").replaceChildren(node("strong",actor.display_name),node("span",actor.role === "patient" ? "Patient" : "Physiotherapist","fine"));
  $("#avatar").textContent = initials(actor.display_name);
  renderNav();
  $("#availability").textContent=capabilities.analysis_ready ? "● Analysis available" : "● Analysis paused";
  $("#availability").title=capabilities.analysis_ready ? "Uploads are checked before results are published." :
    "New analysis is unavailable ("+capabilities.unavailable_reasons.join(", ")+"). Ask the operator to install an approved release.";
  $("#availability").classList.toggle("unavailable",!capabilities.analysis_ready);
  const path = location.pathname;
  if (path.startsWith("/sessions/")) {
    if (actor.role === "physiotherapist") await loadPatients().catch(() => {});
    await refreshDetail(true);
  } else if (path.startsWith("/patients/") && actor.role === "physiotherapist") await showPatient(path.split("/")[2]);
  else if (path === "/monitoring") showMonitoring();
  else if (path === "/drift-scenarios") showScenarios();
  else if (actor.role === "physiotherapist") await showCaseload();
  else await showPatientHome();
}
$("#logout").addEventListener("click",async()=>{try {
  await api("/auth/logout",{method:"POST"}); clearTimeout(pollTimer); clearTimeout(monitorTimer); clearDownload(); selectedFile=null;
  sessionStorage.removeItem("knee:return_to"); document.body.replaceChildren(node("p","Signed out.")); location.replace("/auth/login");
} catch(error){report(error);}});
$("#recording").addEventListener("change",selectFile);
$("#unknown-time").addEventListener("change",()=>{$("#recorded-at").disabled=$("#unknown-time").checked;});
$("#upload-form").addEventListener("submit",submitNew);
$("#abort-upload").addEventListener("click",()=>currentXHR?.abort());
$("#retry-abort").addEventListener("click",()=>currentXHR?.abort());
$("#refresh-history").addEventListener("click",()=>loadHistory().catch(report));
$("#more-history").addEventListener("click",()=>loadHistory(true).catch(report));
$("#refresh-patients").addEventListener("click",()=>loadPatients().catch(report));
$("#more-patients").addEventListener("click",()=>loadPatients(true).catch(report));
$("#filter-all").addEventListener("click",()=>setAllPatients(true));
$("#filter-none").addEventListener("click",()=>setAllPatients(false));
document.addEventListener("click",event=>{ const menu=$("#patient-filter"); if(menu.open && !menu.contains(event.target)) menu.open=false; });
$("#check-status").addEventListener("click",()=>refreshDetail(true));
$("#retry-upload").addEventListener("click",retryUpload);
$("#more-segments").addEventListener("click",()=>loadSegments(true).catch(report));
$("#verify-download").addEventListener("click",verifyDownload);
$("#auto-refresh").addEventListener("change",()=>{ if ($("#auto-refresh").checked) pollMetrics(); else clearTimeout(monitorTimer); });
$("#save-download").addEventListener("click",()=> {
  if(!verifiedURL) return;
  const link=node("a"); link.href=verifiedURL; link.download="results.csv"; document.body.append(link); link.click(); link.remove();
  $("#download-state").textContent="Save requested. Completion depends on your browser and operating system.";
  $("#save-download").hidden=true; setTimeout(clearDownload,60000);
});
document.addEventListener("visibilitychange",()=>{
  clearTimeout(pollTimer);
  if(!document.hidden && currentSession) refreshDetail(true);
  if(!document.hidden && !$("#monitoring-view").hidden && $("#auto-refresh").checked) pollMetrics();
});
window.addEventListener("pagehide",()=>{clearTimeout(pollTimer); clearTimeout(monitorTimer); if(verifiedURL) URL.revokeObjectURL(verifiedURL);});
start().catch(report);
