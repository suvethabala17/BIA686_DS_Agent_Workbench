/* First-time experience: welcome screen, guided setup (one step at a time), friendly progress and the simple
   results view. Presentation only, like app.js: every number shown comes from the API (tool outputs).
   Loaded before app.js; everything here runs only when called, so it may use app.js globals. */
"use strict";

const SAMPLE_TEXT = {
  leaky_churn: "Which customers will cancel? One column secretly gives away the answer.",
  temporal_default: "Which loans will default? Records arrive over time.",
  id_numeric: "A table where an ID number pretends to be a useful input.",
  messy_retail: "Untidy shop data with missing values and duplicate rows.",
  imbalanced_fraud: "Spot rare fraud among thousands of normal payments.",
  clean_housing: "Estimate house prices from a clean, well-behaved table.",
  ticket_multiclass: "Sort support tickets into one of several groups.",
  injection_leak: "A leaky column whose name tries to talk an AI into keeping it.",
};
const FRIENDLY_STEPS = [
  ["principal", "Planning the analysis"],
  ["auditor", "Checking your data for problems"],
  ["guard", "Setting aside columns that give away the answer"],
  ["features", "Trying to build better inputs"],
  ["models", "Training and comparing models"],
  ["explain", "Working out what drives the predictions"],
  ["critic", "Double-checking the work"],
  ["final", "Testing on data it has never seen"],
  ["report", "Writing your report"],
];
const SETUP_STEPS = ["Your data", "Your goal", "What to predict", "How to run"];

const friendlyType = d => (/^(U?Int|Float|Decimal)/.test(d) ? "number" : /^Bool/.test(d) ? "yes / no" : /^(Date|Time|Duration)/.test(d) ? "date / time" : "text");
const aiProfiles = () => S.profiles.filter(p => p.name !== "autopilot");
const aiReady = () => aiProfiles().find(p => p.default && p.key_set) || aiProfiles().find(p => p.key_set) || null;

/* ---------- welcome ---------- */
function renderWelcome() {
  const el = $("#welcome");
  const active = S.active ? S.runs.find(r => r.run_id === S.active || r.api_id === S.active) : null;
  el.innerHTML = `
    ${S.active ? `<div class="notice warn running-note">A run is still working${active ? ` on <b>${esc(active.dataset)}</b>` : ""}. <button class="linkbtn" data-open-active>View its progress</button></div>` : ""}
    <h1>Turn a spreadsheet into a prediction you can trust.</h1>
    <ol class="guide">
      <li><span class="n">1</span><b>Upload a CSV</b><span>One row per case, one column per fact.</span></li>
      <li><span class="n">2</span><b>Say what you want to predict</b><span>In your own words.</span></li>
      <li><span class="n">3</span><b>Review and run</b><span>Free by default; results in a few minutes.</span></li>
    </ol>
    <button class="drop" id="drop" data-upload>
      <svg viewBox="0 0 24 24" width="34" height="34" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 001 1h14a1 1 0 001-1v-3"/></svg>
      <b>${S.uploading ? `Reading ${esc(S.uploading)}…` : "Upload your data"}</b>
      <span>Drag &amp; drop a file here, or click to choose. CSV, TSV, Excel or Parquet.</span>
    </button>
    <div class="or">or <button class="linkbtn" data-samples>try a sample dataset</button></div>
    ${S.samplesOpen ? samplePicker() : ""}`;
}
function samplePicker() {
  return `<div class="modal" data-close-samples><div class="card picker" role="dialog" aria-label="Sample datasets">
    <div class="picker-head"><h3>Sample datasets</h3><span class="mini">Made-up data with known problems, so you can see what the workbench catches.</span><button class="x" data-close-samples title="Close">×</button></div>
    <div class="picker-list">${S.datasets.map(d => `<button class="pick" data-bench="${esc(d.name)}"><b>${esc(d.name.replace(/_/g, " "))}</b><span>${esc(SAMPLE_TEXT[d.name] || d.description)}</span><em class="mono">${int(d.n_rows)} rows</em></button>`).join("") || '<div class="mini">No sample datasets found. Create them with scripts/benchmark_report.py.</div>'}</div>
  </div></div>`;
}

/* ---------- picking data ---------- */
function newFlow(info, source) {
  let mode = "autopilot";
  try { if (localStorage.getItem("mode") === "agents" && aiReady()) mode = "agents"; } catch { /* ignore */ }
  const ai = aiReady();
  return { info, source, step: 1, goal: "", target: "", targetPicked: false, mode, profile: ai ? ai.name : "claude_dev", review: true, busy: false, error: "" };
}
async function inspectData(fd, source, label) {
  notice("");
  S.uploading = label; S.samplesOpen = false;
  if (S.view === "welcome") renderWelcome();
  try {
    const info = await api("/api/datasets/inspect", { method: "POST", body: fd });
    leaveRun("setup");
    S.flow = newFlow(info, source || { upload_id: info.upload_id });
    S.uploading = null; render(); $(".main").scrollTop = 0;
  } catch (e) {
    S.uploading = null;
    leaveRun("welcome"); S.flow = null; render();
    notice(friendlyFileError(label, e.message));
  }
}
function friendlyFileError(name, msg) {
  if (/unsupported file type/i.test(msg)) return `${name} is not a table this tool can read. Please upload a CSV, TSV, Excel (.xlsx) or Parquet file.`;
  if (/larger than/i.test(msg)) return `${name} is too big: ${msg}. Try a sample of the rows.`;
  return `We could not open ${name}. ${msg.replace(/^could not read [^:.]+[:.]\s*/i, "").replace(/^./, c => c.toUpperCase())}`;
}
function onUpload(file) {
  if (!file) return;
  const fd = new FormData(); fd.set("file", file);
  return inspectData(fd, null, file.name);
}
function pickBenchmark(name) {
  const fd = new FormData(); fd.set("benchmark", name);
  return inspectData(fd, { benchmark: name }, name);
}
function initDrop() {
  const accepts = () => S.view === "welcome" || S.view === "setup";
  const over = on => { const d = $("#drop"); if (d) d.classList.toggle("over", on); };
  window.addEventListener("dragover", e => { e.preventDefault(); if (accepts()) over(true); });
  window.addEventListener("dragleave", e => { if (!e.relatedTarget) over(false); });
  window.addEventListener("drop", e => { e.preventDefault(); over(false); const f = e.dataTransfer && e.dataTransfer.files[0]; if (f && accepts()) onUpload(f); });
}

/* ---------- guided setup ---------- */
const NO_TARGET = "__none";  // "No target": group the rows into segments
const SEGMENT_WORDS = /\b(segment\w*|cluster\w*|group\w*)\b/i;
const PREDICT_WORDS = /\b(predict\w*|forecast\w*|estimat\w*|classif\w*|which\s+\w+\s+will)\b/i;
function goalTarget(goal) {
  if (S.flow.info.task === "clustering" || (SEGMENT_WORDS.test(goal) && !PREDICT_WORDS.test(goal))) return NO_TARGET;
  const f = S.flow, usable = f.info.columns.map(c => c.name).filter(n => !f.info.unusable_targets[n]);
  const named = usable.filter(n => new RegExp(`(^|[^A-Za-z0-9_])${n.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}($|[^A-Za-z0-9_])`, "i").test(goal));
  if (named.length === 1) return named[0];
  const s = f.info.suggested_target || (f.info.suggested_targets[0] || {}).column;
  return s && !f.info.unusable_targets[s] ? s : "";
}
function stepData() {
  const i = S.flow.info;
  const head = i.columns.map(c => `<th><span class="mono">${esc(c.name)}</span><small>${friendlyType(c.dtype)}</small></th>`).join("");
  const body = (i.preview || []).map(r => `<tr>${r.map(v => `<td class="mono">${v === null || v === "" ? '<span class="dash">empty</span>' : esc(v)}</td>`).join("")}</tr>`).join("");
  const bad = i.problems.length && (i.clustering_problems || []).length;  // grouping rows needs no target
  return `<h2>Is this your data?</h2>
    <p class="lead"><b>${esc(i.filename.replace(/^[0-9a-f]{8}_/, ""))}</b> · <b class="num">${int(i.n_rows)}</b> rows · <b class="num">${int(i.n_columns)}</b> columns. These are the first rows:</p>
    ${bad ? `<div class="edge"><b>This file cannot be analysed yet.</b><ul>${i.problems.map(p => `<li>${esc(p)}</li>`).join("")}</ul></div>` : ""}
    ${i.problems.length && !bad ? `<div class="edge">${i.problems.map(p => esc(p)).join(" ")} The rows can still be grouped into segments.</div>` : ""}
    <div class="tscroll preview"><table class="t"><tr>${head}</tr>${body}</table></div>
    <div class="actions">${bad ? '<button class="btn primary" data-upload>Upload a different file</button>' : '<button class="btn primary" data-next>Yes, continue →</button><button class="btn ghost" data-upload>Use a different file</button>'}</div>`;
}
function stepGoal() {
  const f = S.flow, ex = f.info.example_goals || [];
  const sample = f.info.suggested_goal ? [{ text: f.info.suggested_goal.replace(/^./, c => c.toUpperCase()), target: f.info.task === "clustering" ? NO_TARGET : f.info.suggested_target, task: f.info.task }] : [];
  const seen = new Set();  // a sample's own goal can repeat an example
  const mapped = ex.map(g => (g.task === "clustering" ? { ...g, target: NO_TARGET } : g));
  const predict = mapped.filter(g => g.target !== NO_TARGET && (!sample.length || g.target === f.info.suggested_target));
  const group = sample.some(g => g.target === NO_TARGET) ? [] : mapped.filter(g => g.target === NO_TARGET);
  const goals = [...sample, ...predict.slice(0, 3 - sample.length - Math.min(group.length, 1)), ...group.map(g => ({ ...g, text: g.text.replace(/^./, c => c.toUpperCase()) }))]
    .filter(g => { const k = g.text.toLowerCase(); return !seen.has(k) && seen.add(k); }).slice(0, 3);
  f.examples = goals;
  return `<h2>What do you want to find out?</h2>
    <p class="lead">Predict a column, or group similar rows into segments. Say it the way you would tell a colleague.</p>
    <textarea id="goalInput" rows="2" placeholder="e.g. predict which customers will cancel and tell me why">${esc(f.goal)}</textarea>
    ${goals.length ? `<div class="examples"><span class="mini">Examples (click one):</span>${goals.map((g, n) => `<button class="example" data-example="${n}">${esc(g.text)}</button>`).join("")}</div>` : ""}
    <div class="actions"><button class="btn primary" data-next id="goalNext" ${f.goal.trim() ? "" : "disabled"}>Continue →</button><button class="btn ghost" data-step="1">Back</button></div>`;
}
function stepTarget() {
  const f = S.flow, i = f.info;
  const sug = i.suggested_targets.map(s => s.column);
  const cols = [...new Set([...sug, ...i.columns.map(c => c.name)])];
  const task = (i.suggested_targets.find(s => s.column === f.target) || {}).task_type;
  const what = { binary: "It has two outcomes, so the model will say which one is likely.", multiclass: "It has a few groups, so the model will pick the likely one.", regression: "It is a number, so the model will estimate it." }[task] || "";
  return `<h2>Which column holds the answer?</h2>
    <p class="lead">The model learns to predict this column from the others. No such column? Choose “No target”.</p>
    <select class="select big" id="targetSelect"><option value="">Choose a column…</option><option value="${NO_TARGET}" ${f.target === NO_TARGET ? "selected" : ""}>No target — group the rows into segments</option>${cols.map(c => `<option value="${esc(c)}" ${c === f.target ? "selected" : ""} ${i.unusable_targets[c] ? "disabled" : ""}>${esc(c)}${i.unusable_targets[c] ? ` — cannot be predicted: ${esc(i.unusable_targets[c])}` : sug.includes(c) ? "  (suggested)" : ""}</option>`).join("")}</select>
    <p class="mini hint">${esc(f.target === NO_TARGET ? "Nothing is predicted: similar rows are grouped, and each group is described." : what)}</p>
    <div class="actions"><button class="btn primary" data-next id="targetNext" ${f.target ? "" : "disabled"}>Continue →</button><button class="btn ghost" data-step="2">Back</button></div>`;
}
function stepRun() {
  const f = S.flow, ai = aiReady();
  const card = (mode, name, price, text, disabled) => `<button class="mode ${f.mode === mode ? "on" : ""}" data-mode="${mode}" ${disabled ? "disabled" : ""} aria-pressed="${f.mode === mode}"><span class="radio"></span><b>${name} <em>${price}</em></b><span>${text}</span></button>`;
  const prof = S.profiles.find(p => p.name === f.profile);
  return `<h2>How should it run?</h2>
    <p class="lead">Both modes compute every number with the same code. The difference is who makes the judgement calls.</p>
    <div class="modes">
      ${card("autopilot", "Autopilot", "free, fixed recipe", "The same steps every time, decided by rules. No AI and no API key. It cannot tell what your columns mean.")}
      ${card("agents", "AI agents", "about 2¢, adapts to your goal", ai ? "Language-model agents read your goal and reason about what columns mean, e.g. spotting a fact only known after the outcome." : "Needs an API key: add ANTHROPIC_API_KEY to the .env file and restart.", !ai)}
    </div>
    ${f.mode === "agents" ? `<div class="advanced"><label class="mini" for="profileSelect">AI model setup</label><select class="select" id="profileSelect">${aiProfiles().map(p => `<option value="${esc(p.name)}" ${p.name === f.profile ? "selected" : ""} ${p.key_set ? "" : "disabled"}>${esc(p.name)}${p.key_set ? "" : " (no key)"}</option>`).join("")}</select><span class="mini">${esc(prof ? prof.hint : "")} Summaries of your columns (not your rows) are sent to the model provider.</span></div>` : ""}
    <label class="chk"><input type="checkbox" id="reviewChk" ${f.review ? "checked" : ""}> Let me check which columns get excluded before any model is trained</label>
    <div class="summary-line">${f.target === NO_TARGET ? 'Group <b class="num">' + int(f.info.n_rows) + "</b> rows into segments (no target)" : `Predict <span class="col-tag">${esc(f.target)}</span> from <b class="num">${int(f.info.n_rows)}</b> rows`}: “${esc(f.goal)}”</div>
    <div class="actions"><button class="btn primary big" data-run-now ${f.busy ? "disabled" : ""}>${f.busy ? "Starting…" : "▶ Run"}</button><button class="btn ghost" data-step="3">Back</button></div>`;
}
function renderSetup() {
  const f = S.flow, el = $("#setup");
  if (!f) { el.innerHTML = ""; return; }
  const done = [f.info.filename.replace(/^[0-9a-f]{8}_/, ""), f.goal, f.target === NO_TARGET ? "no target" : f.target, ""];
  const crumbs = SETUP_STEPS.map((name, n) => {
    const k = n + 1, state = k < f.step ? "done" : k === f.step ? "now" : "todo";
    return `<li class="${state}">${state === "done" ? `<button data-step="${k}" title="Change"><span class="n">✓</span><b>${name}</b><small>${esc(done[n])}</small></button>` : `<span><span class="n">${k}</span><b>${name}</b></span>`}</li>`;
  }).join("");
  el.innerHTML = `<ol class="crumbs">${crumbs}</ol>${f.error ? `<div class="notice err">${esc(f.error)}</div>` : ""}<div class="card stepcard">${[stepData, stepGoal, stepTarget, stepRun][f.step - 1]()}</div>`;
  const g = $("#goalInput");
  if (g) { g.focus(); g.setSelectionRange(g.value.length, g.value.length); }
}
function gotoStep(k) {
  const f = S.flow;
  if (k === 3 && !f.targetPicked) f.target = goalTarget(f.goal);
  f.step = k; f.error = ""; renderSetup(); $(".main").scrollTop = 0;
}
async function startRun() {
  const f = S.flow;
  if (!f || f.busy) return;
  const fd = new FormData();
  fd.set("goal", f.goal.trim());
  if (f.target === NO_TARGET) fd.set("task", "clustering"); else fd.set("target", f.target);
  fd.set("profile", f.mode === "autopilot" ? "autopilot" : f.profile);
  fd.set("review_decisions", f.review ? "true" : "false");
  if (f.source.benchmark) fd.set("benchmark", f.source.benchmark); else fd.set("upload_id", f.source.upload_id);
  f.busy = true; f.error = ""; renderSetup();
  try {
    const r = await api("/api/runs", { method: "POST", body: fd });
    S.flow = null; notice("");
    selectRun(r.run_id); loadRuns();
  } catch (e) { f.busy = false; f.error = /in progress/i.test(e.message) ? "Another run is still working. Wait for it to finish (see Past runs), then press Run again." : e.message; renderSetup(); }
}

/* clicks that belong to the welcome screen and the guided setup; true when handled */
function flowClick(t) {
  if (t.closest("[data-upload]")) { $("#fileInput").click(); return true; }
  if (t.closest("[data-samples]")) { S.samplesOpen = true; renderWelcome(); return true; }
  const bn = t.closest("[data-bench]");
  if (bn) { pickBenchmark(bn.dataset.bench); return true; }
  const close = t.closest("[data-close-samples]");
  if (close && (close === t || close.tagName === "BUTTON")) { S.samplesOpen = false; renderWelcome(); return true; }
  if (t.closest("[data-open-active]")) { const r = S.runs.find(x => x.run_id === S.active || x.api_id === S.active); selectRun(r ? r.api_id : S.active); return true; }
  if (t.closest("[data-home]")) { goHome(); return true; }
  if (t.closest("[data-score]")) { S.simpleScore = !S.simpleScore; renderSimple(); renderPanel(); if (S.simpleScore) $("#simpleScore").scrollIntoView({ behavior: "smooth", block: "nearest" }); return true; }
  const f = S.flow;
  if (!f || S.view !== "setup") return false;
  if (t.closest("[data-next]")) { gotoStep(f.step + 1); return true; }
  const st = t.closest("[data-step]");
  if (st) { gotoStep(+st.dataset.step); return true; }
  const ex = t.closest("[data-example]");
  if (ex) { const g = f.examples[+ex.dataset.example]; f.goal = g.text; if (g.target) { f.target = g.target; f.targetPicked = true; } renderSetup(); renderChat(); return true; }
  const m = t.closest("[data-mode]");
  if (m) { f.mode = m.dataset.mode; try { localStorage.setItem("mode", f.mode); } catch { /* ignore */ } renderSetup(); return true; }
  if (t.closest("[data-run-now]")) { startRun(); return true; }
  return false;
}
document.addEventListener("input", e => {
  const f = S.flow;
  if (!f || e.target.id !== "goalInput") return;
  f.goal = e.target.value; f.targetPicked = false;
  $("#goalNext").disabled = !f.goal.trim();
});
document.addEventListener("change", e => {
  const f = S.flow;
  if (!f) return;
  if (e.target.id === "targetSelect") { f.target = e.target.value; f.targetPicked = true; renderSetup(); }
  if (e.target.id === "profileSelect") { f.profile = e.target.value; renderSetup(); }
  if (e.target.id === "reviewChk") f.review = e.target.checked;
});
document.addEventListener("keydown", e => {
  if (e.key === "Enter" && !e.shiftKey && e.target.id === "goalInput") { e.preventDefault(); if (S.flow.goal.trim()) gotoStep(3); }
  if (e.key === "Escape" && S.samplesOpen && S.view === "welcome") { S.samplesOpen = false; renderWelcome(); }
});

/* ---------- friendly progress (simple view) ---------- */
function renderFriendly() {
  const el = $("#friendly");
  if (S.view !== "run" || S.full) { el.innerHTML = ""; return; }
  const st = S.status;
  if (!st) { el.innerHTML = waiting("Opening the run…"); return; }
  if (st.state === "failed" || st.state === "interrupted") {
    el.innerHTML = `<div class="card stepcard"><h2>${st.state === "failed" ? "This run could not finish" : "This run was interrupted"}</h2><p class="lead">${st.state === "failed" ? "Something in the data or the setup stopped it. Your file was not changed." : "The program was closed while it was working. Start it again to get results."}</p>${st.error ? `<div class="edge"><span class="mono">${esc(st.error)}</span></div>` : ""}<div class="actions"><button class="btn primary" data-home>Start again</button><button class="btn ghost" data-full>Show details</button></div></div>`;
    return;
  }
  if (st.done && st.state !== "awaiting_review") {
    el.innerHTML = st.state === "stopped" ? `<div class="notice warn">The run stopped early: ${esc(st.stop_reason || "unknown reason")}. The results below are incomplete.</div>` : "";
    return;
  }
  const by = Object.fromEntries(st.team.map(t => [t.id, t]));
  const paused = st.state === "awaiting_review";
  const now = FRIENDLY_STEPS.find(([id]) => by[id] && by[id].status === "running");
  const grouping = !!(by.models && /clustering/i.test(by.models.label));
  const CLUSTER_WORDS = { guard: "Setting aside ID numbers and constant columns", models: "Looking for groups and choosing how many", explain: "Describing each segment" };
  const say = (id, words) => (grouping && CLUSTER_WORDS[id] ? CLUSTER_WORDS[id] : id === "features" && st.profile === "autopilot" ? "Preparing the inputs" : words);  // autopilot invents none
  const rows = FRIENDLY_STEPS.filter(([id]) => !grouping || by[id]).map(([id, words]) => {
    const text = say(id, words);
    const s = (by[id] || {}).status || "pending";
    const k = s === "done" || s === "warning" ? "done" : s === "running" ? "running" : s;
    return `<li class="st-${k}"><span class="a-ico">${k === "done" ? "✓" : k === "failed" ? "✕" : ""}</span>${esc(text)}${k === "running" ? "…" : ""}</li>`;
  }).join("");
  el.innerHTML = `<div class="card stepcard progresscard ${paused ? "paused" : ""}">
    <h2>${paused ? "Your turn: check what will be excluded" : `${esc(now ? say(...now) : "Getting ready")}…`}</h2>
    <p class="lead">${paused ? "Nothing is trained until you answer below. The run is saved, so you can come back later." : "This usually takes a few minutes. The run keeps going if you leave this page."}</p>
    ${paused ? "" : `<div class="bigmeter"><i style="width:${Math.max(4, st.progress.pct)}%"></i></div><div class="mini">Step ${int(st.progress.done)} of ${int(st.progress.total)} done · ${int(st.elapsed_s)} s so far</div><ul class="friendly-steps">${rows}</ul>`}
  </div>`;
}

/* ---------- simple results ---------- */
function renderSimple() {
  const el = $("#simple"), r = S.results;
  if (S.view !== "run" || S.full) { el.innerHTML = ""; return; }
  if (!r || !S.status || !S.status.done || S.status.state === "awaiting_review") { el.innerHTML = ""; return; }
  const report = r.report.has_html;
  const tail = `<div class="actions result-actions">
      <button class="btn primary" data-score ${r.whatif || (r.clustering && r.clustering.meaningful === false) ? 'disabled title="No model is saved for this run"' : ""}>${S.simpleScore ? "Hide scoring" : "Score new data"}</button>
      ${report ? `<a class="btn" href="/api/runs/${S.runKey}/report" download="report.html">⬇ Download report</a><a class="btn ghost" href="/api/runs/${S.runKey}/report" target="_blank">Open report ↗</a>` : '<button class="btn" disabled>No report for this run</button>'}
      <span class="spacer"></span><button class="btn ghost" data-full>Show full analysis</button>
    </div>
    <div id="simpleScore"></div>`;
  if (isClustering(r)) return clusterSimple(r, el, tail);
  const drivers = r.diagnostics.shap.features.slice(0, 5);
  const kd = r.key_decisions || [];
  const who = { policy: "automatic rule", principal: "AI project lead", override: "override", user: "you" };
  const decided = kd.length
    ? `<ul class="decisions">${kd.map(d => `<li><span class="col-tag">${esc(d.column)}</span> <span class="mini">left out by ${esc(who[d.by] || d.by)}</span><p>${esc(d.reason)}</p></li>`).join("")}</ul>`
    : '<div class="mini">No column was left out: none looked like it gave away the answer, was an ID, or had a single value.</div>';
  el.innerHTML = `
    <div class="card gcard summary"><h4>Summary</h4>${r.executive_summary ? `<p>${esc(r.executive_summary)}</p>` : `<p>${esc(r.run.stop_reason || "No summary was written for this run.")}</p>`}${r.limitations ? `<div class="mini limits"><b>Keep in mind:</b> ${esc(r.limitations)}</div>` : ""}</div>
    <div class="grid2">
      <div class="card gcard"><h4>What drives the predictions${info(r.tips.chart_shap)}</h4>${drivers.length ? `<div class="g-sub">The ${drivers.length} inputs with the most influence. Longer bar, more influence.</div><div id="c_simple" class="chart short"></div>` : waiting(r.whatif ? "A what-if does not redo the explanation; see the original run." : "No explanation is available for this run.")}</div>
      <div class="card gcard"><h4>Key decisions: what was left out, and why</h4>${decided}</div>
    </div>
    ${tail}`;
  if (drivers.length) plot("c_simple", [{ type: "bar", orientation: "h", y: drivers.map(x => x.feature).reverse(), x: drivers.map(x => x.share).reverse(), marker: { color: "#8b7bff" }, text: drivers.map(x => pct(x.share)).reverse(), textposition: "outside", cliponaxis: false, hovertemplate: "<b>%{y}</b><br>%{x:.1%} of the influence<extra></extra>" }],
    baseLayout({ showlegend: false, margin: { l: 130, r: 48, t: 4, b: 8 }, xaxis: axis({ visible: false }), yaxis: axis({ automargin: true, gridcolor: "rgba(0,0,0,0)" }), bargap: 0.35 }));
}

/* ---------- Evaluation page: autopilot vs AI agents (docs/AUTOPILOT_VS_AGENTS.md) ---------- */
function autopilotCompare() {
  const d = S.avp;
  if (!d || !d.rows || !d.rows.length) return "";
  const score = (m, s) => (s ? metricFmt(m, s.test_score) : "—");
  const frac = (a, b) => (isNum(a) && isNum(b) && b ? `${a}/${b}` : "—");
  const secs = s => (s && isNum(s.seconds) ? `${(s.seconds / 60).toFixed(1)} min` : "—");
  const rows = d.rows.map(x => `<tr><td>${esc(x.dataset)} ${chip(x.kind, "mute")}</td><td>${esc(x.metric || "")}</td>
    <td class="r num">${x.autopilot ? frac(x.autopilot.detected, x.autopilot.planted) : "—"}</td><td class="r num">${x.agents ? frac(x.agents.detected, x.agents.planted) : "—"}</td>
    <td class="r num">${x.autopilot ? frac(x.autopilot.leaks_excluded, x.autopilot.leaks) : "—"}</td><td class="r num">${x.agents ? frac(x.agents.leaks_excluded, x.agents.leaks) : "—"}</td>
    <td class="r num">${score(x.metric, x.autopilot)}</td><td class="r num">${score(x.metric, x.agents)}</td>
    <td class="r num">${secs(x.autopilot)}</td><td class="r num">${secs(x.agents)}</td>
    <td class="r num">${x.agents ? usd(x.agents.cost_usd, 3) : "—"}</td></tr>`).join("");
  return `<div class="card gcard avp"><h4>Autopilot (free) vs AI agents (claude_dev)</h4><div class="g-sub">Autopilot costs $0 on every run. “Detected” and “Leaks out” are only known for the synthetic datasets with planted problems, and the one known leak in bank_marketing.</div>
    <div class="tscroll"><table class="t"><tr><th>Dataset</th><th>Metric</th><th class="r">Detected: auto</th><th class="r">AI</th><th class="r">Leaks out: auto</th><th class="r">AI</th><th class="r">Held-out: auto</th><th class="r">AI</th><th class="r">Time: auto</th><th class="r">AI</th><th class="r">AI cost</th></tr>${rows}</table></div>
    ${(d.notes || []).map(n => `<div class="mini" style="margin-top:6px">${esc(n)}</div>`).join("")}</div>`;
}
