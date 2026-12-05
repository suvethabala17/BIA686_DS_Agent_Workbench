/* DS Agent Workbench dashboard. Presentation only: every number shown comes from the API (tool outputs);
   nothing here computes a statistic. A missing value is drawn as an em dash. */
"use strict";
const $ = (s, el = document) => el.querySelector(s);
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const DASH = '<span class="dash">—</span>';
const isNum = v => typeof v === "number" && Number.isFinite(v);
const fmt = (v, nd = 3) => (isNum(v) ? v.toFixed(nd) : "—");
const pct = (v, nd = 0) => (isNum(v) ? (v * 100).toFixed(nd) + "%" : "—");
const usd = (v, nd = 4) => (isNum(v) ? "$" + v.toFixed(nd) : "—");
const int = v => (isNum(v) ? Math.round(v).toLocaleString("en-US") : "—");
const metricFmt = (m, v) => (!isNum(v) ? "—" : m === "rmse" || m === "mae" ? v.toLocaleString("en-US", { maximumSignificantDigits: 5 }) : v.toFixed(3));
const D = v => (v == null || v === "" ? DASH : esc(v));
const FAM = { random_forest: "Random forest", lightgbm: "LightGBM", xgboost: "XGBoost", dummy: "Dummy baseline" };
const TREES = ["random_forest", "lightgbm", "xgboost"];
const taskType = () => (S.results && S.results.run.task_type) || null;
/* display name of a model family: "linear" is logistic regression (classification) or linear regression */
const title = s => s === "linear" ? (taskType() === "regression" ? "Linear regression" : "Logistic regression") : FAM[s] || (s ? String(s).replace(/_/g, " ").replace(/^./, c => c.toUpperCase()) : "");
const lower = s => (/^[A-Z][a-z]/.test(s) ? s[0].toLowerCase() + s.slice(1) : s);
const timeOf = ts => { try { return new Date(ts).toLocaleTimeString("en-GB", { hour12: false }); } catch { return ""; } };
/* a UTC timestamp shown in the viewer's LOCAL time zone */
const localWhen = iso => { if (!iso) return "—"; const d = new Date(iso); return isNaN(d) ? String(iso) : d.toLocaleString(undefined, { month: "short", day: "numeric", hour: "2-digit", minute: "2-digit" }); };

const S = {
  runKey: null, status: null, results: null, events: [], seen: new Set(), cursor: "0.0", sig: "", filter: null, drawer: null,
  tab: "diag", plain: false, datasets: [], profiles: [], runs: [], sel: null, curveIdx: 0, timer: null, evals: null, evalId: null,
  evalData: null, compare: null, thr: null,
  view: "welcome", full: false, flow: null, samplesOpen: false, simpleScore: false, active: null, avp: undefined,
};
const GROUP = { principal: "principal", data_auditor: "auditor", policy: "guard", feature_engineer: "features", model_builder: "models", explainer: "explain", critic: "critic" };
const TEAM_LABEL = { principal: "Principal", auditor: "Data Auditor", guard: "Leakage Guard", features: "Feature Engineer", models: "Model Builder", explain: "Explainer", critic: "Critic", final: "Final Evaluation", report: "Report", system: "System" };

async function api(path, opts) {
  const r = await fetch(path, opts);
  let body = null;
  try { body = await r.json(); } catch { /* not json */ }
  if (!r.ok) throw new Error((body && body.detail) || `${r.status} ${r.statusText}`);
  return body;
}
function notice(msg, kind = "err") { $("#notice").innerHTML = msg ? `<div class="notice ${kind}">${esc(msg)}</div>` : ""; if (msg && kind !== "err") setTimeout(() => ($("#notice").innerHTML = ""), 6000); }

/* ---------- plotly theme ---------- */
const COLORMAP = { "#0072B2": "#6ea8ff", "#D55E00": "#ff8a6b", "#E69F00": "#f5b544", "#009E73": "#3ecf8e", "#CC79A7": "#e58ac0", "#56B4E9": "#7fd0ff", "#F0E442": "#f0e442", "#000000": "#e7ebf7", "#E5E5E5": "#232c46", "#333333": "#b4bcd6", "#EEEEEE": "#1c2540", "#FFFFFF": "#161d33" };
const GRID = "rgba(120,135,180,.14)";
function axis(extra = {}) { return Object.assign({ gridcolor: GRID, zerolinecolor: "rgba(120,135,180,.28)", linecolor: "rgba(120,135,180,.25)", tickfont: { size: 11, color: "#8e97b5" }, title: { font: { size: 11.5, color: "#8e97b5" }, standoff: 8 }, automargin: true }, extra); }
function baseLayout(extra = {}) {
  return Object.assign({ paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)", font: { family: "Inter,Segoe UI,sans-serif", size: 12, color: "#b4bcd6" }, margin: { l: 52, r: 14, t: 40, b: 42 }, xaxis: axis(), yaxis: axis(), legend: { orientation: "h", x: 0, y: 1.03, yanchor: "bottom", font: { size: 11.5, color: "#b4bcd6" } }, hoverlabel: { bgcolor: "#0b1020", bordercolor: "#2d3856", font: { family: "Inter", size: 12, color: "#e7ebf7" } }, showlegend: true }, extra);
}
function retheme(fig) {
  const f = JSON.parse(JSON.stringify(fig).replace(/#[0-9A-Fa-f]{6}/g, m => COLORMAP[m.toUpperCase()] || m));
  for (const tr of f.data || []) {
    if (tr.type === "heatmap") { tr.colorscale = [[0, "#141b30"], [1, "#4b5bd6"]]; tr.textfont = { color: "#ffffff", size: 13 }; }
    if (typeof tr.name === "string") tr.name = tr.name.replace(/\b(linear|random_forest)\b/g, m => lower(title(m)));  // display names
  }
  // a text label on a point near the right edge (e.g. "recommended: 2560") is drawn leftward and never clipped
  const xs = (f.data || []).flatMap(t => (Array.isArray(t.x) ? t.x.filter(isNum) : []));
  const xmid = xs.length ? (Math.min(...xs) + Math.max(...xs)) / 2 : null;
  for (const tr of f.data || []) {
    if (!String(tr.mode || "").includes("text") || !Array.isArray(tr.x)) continue;
    tr.cliponaxis = false;
    if (xmid != null && isNum(tr.x[0]) && /center/.test(tr.textposition || "top center")) tr.textposition = tr.x[0] > xmid ? "top left" : "top right";
  }
  const old = f.layout || {};
  const lay = baseLayout({ showlegend: old.showlegend !== false });
  for (const k of Object.keys(old)) if (/^(x|y)axis\d*$/.test(k)) lay[k] = axis({ ...old[k], gridcolor: GRID, zerolinecolor: "rgba(120,135,180,.28)", title: typeof old[k].title === "string" ? { text: old[k].title, font: { size: 11.5, color: "#8e97b5" } } : { ...(old[k].title || {}), font: { size: 11.5, color: "#8e97b5" } }, tickfont: { size: 11, color: "#8e97b5" } });
  for (const k of ["shapes", "annotations", "barmode"]) if (old[k]) lay[k] = old[k];
  if (old.legend) lay.legend = { ...lay.legend, x: old.legend.x ?? 0, y: old.legend.x != null ? old.legend.y : 1.03, yanchor: old.legend.x != null ? undefined : "bottom", orientation: old.legend.orientation || (old.legend.x != null ? "v" : "h") };
  // charts with text annotations (e.g. "recommended: 2560" beside a line) get room on the right so it is not cut
  lay.margin = { l: 56, r: (old.annotations || []).length ? 72 : 14, t: old.showlegend === false ? 12 : 40, b: 46 };
  f.layout = lay;
  return f;
}
function plot(id, data, layout) {
  const el = document.getElementById(id);
  if (!el || !window.Plotly) return;
  Plotly.react(el, data, layout, { displayModeBar: false, responsive: true });
}
function plotFig(id, fig) { if (fig) { const f = retheme(fig); plot(id, f.data, f.layout); } }

/* ---------- small ui helpers ---------- */
const info = text => (text ? `<span class="ibtn" tabindex="0" data-t="${esc(text)}">i</span>` : "");
const plainCap = text => (text ? `<div class="plain-cap"><b>In plain English:</b> ${esc(text)}</div>` : "");
const plainSub = text => `<div class="plain-sub">${esc(text)}</div>`;
function gcard(titleTxt, tip, body, o = {}) {
  return `<div class="card gcard ${o.cls || ""}"><h4>${esc(titleTxt)}${info(tip)}${o.right ? `<span class="spacer"></span>${o.right}` : ""}</h4>${o.plain ? plainSub(o.plain) : ""}${o.sub ? `<div class="g-sub">${o.sub}</div>` : ""}${body}${o.noCap ? "" : plainCap(tip)}</div>`;
}
const waiting = msg => `<div class="waiting">${esc(msg)}</div>`;
const chip = (txt, kind = "mute") => `<span class="chip ${kind}">${esc(txt)}</span>`;

/* ---------- header ---------- */
function renderPill() {
  const el = $("#datasetPill");
  const r = S.view === "run" && S.results && S.runKey ? S.results.run : null;
  const d = r ? { name: r.dataset.filename, rows: r.dataset.rows, cols: r.dataset.cols, target: r.dataset.target } : null;
  el.classList.toggle("hidden", !d);
  el.innerHTML = d ? `<b class="p-name" title="${esc(d.name)}">${esc(d.name)}</b><span class="sep p-dims-sep">|</span><span class="mono p-dims">${int(d.rows)} × ${int(d.cols)}</span><span class="sep">|</span><span>${r.task_type === "clustering" ? '<span class="tgt mono">segments</span> (no target)' : `target <span class="tgt mono">${d.target ? esc(d.target) : "—"}</span>`}</span>` : "";
}
/* past runs: a menu grouped into the user's own runs and evaluation runs, newest first, LOCAL time, searchable */
const runTime = r => Date.parse(r.created_iso || (r.created ? r.created.replace(" ", "T") + "Z" : "")) || 0;
const STATE_KIND = { finished: "good", running: "info", failed: "bad", stopped: "warn", interrupted: "warn" };
function renderPast() {
  const menu = $("#pastMenu");
  if (menu.classList.contains("hidden")) return;
  const q = (S.pastQ || "").trim().toLowerCase();
  const match = r => !q || [r.dataset, r.goal, r.state, r.profile, localWhen(r.created_iso), r.run_id, r.source].join(" ").toLowerCase().includes(q);
  const sorted = [...S.runs].sort((a, b) => runTime(b) - runTime(a));
  const item = r => `<button class="pm-item ${r.api_id === S.runKey ? "cur" : ""}" data-run="${esc(r.api_id)}" title="${esc(r.goal || "")}">
      <span class="pm-when">${esc(localWhen(r.created_iso))}</span><span class="pm-data">${esc(r.dataset || "?")}</span>
      <span class="pm-goal">${esc(r.goal || "")}</span>${chip(r.state, STATE_KIND[r.state] || "mute")}${r.source !== "runs" ? `<span class="pm-src">${esc(r.source.replace(/^eval:/, ""))}</span>` : ""}</button>`;
  const group = (name, rows) => (rows.length ? `<div class="pm-group">${esc(name)} <span class="mini">${rows.length}</span></div>${rows.map(item).join("")}` : "");
  const mine = sorted.filter(r => r.source === "runs" && match(r)), evals = sorted.filter(r => r.source !== "runs" && match(r));
  const search = S.runs.length > 15 ? `<input id="pastSearch" class="pm-search" type="search" placeholder="Search ${S.runs.length} runs…" value="${esc(S.pastQ || "")}" autocomplete="off">` : "";
  const keep = document.activeElement && document.activeElement.id === "pastSearch";
  menu.innerHTML = `${search}<button class="pm-item pm-new" data-run="__new">+ New analysis</button><div class="pm-list">${group("My runs", mine)}${group("Evaluation runs", evals)}${!mine.length && !evals.length ? `<div class="mini" style="padding:10px">${S.runs.length ? "No run matches." : "No runs yet."}</div>` : ""}</div>`;
  if (keep) { const s = $("#pastSearch"); s.focus(); s.setSelectionRange(s.value.length, s.value.length); }
}
function togglePast(open) {
  const m = $("#pastMenu");
  const on = open ?? m.classList.contains("hidden");
  m.classList.toggle("hidden", !on);
  if (on) { renderPast(); const s = $("#pastSearch"); if (s) s.focus(); }
}
function selectRun(key) {
  clearTimeout(S.timer);
  S.goalShown = false;
  Object.assign(S, { view: "run", simpleScore: false, runKey: key, status: null, results: null, events: [], seen: new Set(), cursor: "0.0", sig: "", filter: null, drawer: null, thr: null, curveIdx: 0, card: undefined, scored: null, review: null, reviewAns: {}, reviewErr: null });
  $("#review").innerHTML = ""; $("#handled").innerHTML = "";
  render(); tick(); syncChat();
}

/* ---------- polling ---------- */
async function loadRuns() { try { const r = await api("/api/runs"); S.runs = r.runs; S.active = r.active_run; renderPast(); } catch { /* ignore */ } }
async function tick() {
  if (!S.runKey) return;
  const key = S.runKey;
  try {
    const st = await api(`/api/runs/${key}/status?cursor=${S.cursor}`);
    if (key !== S.runKey) return;
    S.status = st; S.cursor = st.cursor;
    for (const e of st.events) if (!S.seen.has(e.id)) { S.seen.add(e.id); S.events.push(e); }
    S.events.sort((a, b) => (a.ts || "").localeCompare(b.ts || ""));
    const sig = `${st.progress.done}|${st.state}|${st.team.map(t => t.status).join("")}`;
    renderTeam(); renderLog(); renderBusy(); renderDrawer();
    // just after Run there is nothing saved yet: ask for results once a step has finished (or the run ended)
    if (sig !== S.sig && (st.progress.done > 0 || st.done)) { S.sig = sig; await loadResults(); }
    if (S.view === "run") { renderLayout(); renderFriendly(); renderHandled(); }
    await renderReview();
    if (st.done) { loadRuns(); return; }
  } catch (e) { notice(e.message); return; }
  S.timer = setTimeout(tick, 1400);
}
async function loadResults() {
  const key = S.runKey;
  try {
    const r = await api(`/api/runs/${key}/results`);
    if (key !== S.runKey) return;
    S.results = r;
    if (S.view !== "run") return;
    renderPill(); renderLayout(); renderTabs(); renderKpis(); renderSimple(); renderPanel(); renderBundle(); renderDrawer(); renderChat();
  } catch (e) { if (/no readable state/.test(e.message)) S.sig = ""; else notice(e.message); }
}

/* ---------- team + log ---------- */
const ICON = { done: "✓", warning: "!", failed: "✕", running: "", pending: "", skipped: "–" };
const INITIALS = { principal: "P", auditor: "DA", guard: "LG", features: "FE", models: "MB", explain: "EX", critic: "CR", final: "HO", report: "RP" };  // icon rail (HO = held-out)
function renderTeam() {
  const st = S.status;
  const team = st ? st.team : Object.keys(TEAM_LABEL).filter(k => k !== "system").map(id => ({ id, label: TEAM_LABEL[id], role: "", plain: "", status: "pending" }));
  const prog = st ? st.progress : { done: 0, total: 9, pct: 0 };
  const stat = (lab, v) => `<div class="mini">${lab}<b>${v}</b></div>`;
  $("#team").innerHTML = `<h3>Agent team</h3>
    <div class="team-prog"><div class="meter"><i style="width:${prog.pct}%"></i></div><span class="mono">${prog.done}/${prog.total}</span></div>` +
    team.map(t => `<div class="agent st-${t.status} ${S.filter === t.id ? "sel" : ""}" data-agent="${t.id}" data-name="${esc(t.label)}${t.badge ? " · " + esc(t.badge) : ""}" title="${esc(t.label)}: ${esc(S.plain ? t.plain : t.role)}. Click to filter the event log and open details." tabindex="0">
      <div class="a-ico">${ICON[t.status] ?? ""}<span class="a-init">${INITIALS[t.id] || esc(t.label.slice(0, 2))}</span></div>
      <div class="a-body"><div class="a-name">${esc(t.label)}</div><div class="a-sub">${esc(S.plain ? t.plain : t.role)}</div></div>
      ${t.badge ? `<span class="badge">${esc(t.badge)}</span>` : (isNum(t.seconds) && t.seconds > 0 && t.status !== "pending" ? `<span class="mini mono">${t.seconds.toFixed(0)}s</span>` : "")}
    </div>`).join("") +
    `<div class="team-foot">${stat("Elapsed", st ? `${int(st.elapsed_s)}s` : "—")}${stat("Cost", st ? usd(st.cost_usd, 3) : "—")}${stat("Tokens", st ? int(st.tokens) : "—")}${stat("LLM requests", st ? int(st.requests) : "—")}</div>`;
}
function evHtml(e, withMeta = true) {
  const meta = [];
  if (e.kind === "llm") { meta.push(e.model || "", isNum(e.tokens_in) ? `${int(e.tokens_in)}→${int(e.tokens_out)} tok` : "", e.cost_usd != null ? usd(e.cost_usd, 4) : "", isNum(e.seconds) ? e.seconds.toFixed(1) + "s" : ""); }
  else if (isNum(e.seconds)) meta.push(e.seconds.toFixed(2) + "s");
  const cls = e.ok === false ? "bad" : e.kind === "node" || e.kind === "policy" ? "node" : e.kind === "warn" ? "warn" : "";
  if (e.kind === "recovery") return `<div class="ev warn" title="${esc(e.reason || "")}"><span class="ts">${timeOf(e.ts)}</span><span class="tag t-${e.group || "system"}">${esc(TEAM_LABEL[e.group] || e.agent_label || "System")}</span><span class="tx">⚠ ${esc(e.text)}${e.reason ? ` — ${esc(e.reason)}` : ""}</span></div>`;
  const tx = e.kind === "tool" ? `⚙ ${esc(e.text)}${e.ok === false ? " failed" : ""}` : e.kind === "llm" ? `✦ ${esc(e.text)}` : esc(e.text);
  return `<div class="ev ${cls}"><span class="ts">${timeOf(e.ts)}</span><span class="tag t-${e.group || "system"}">${esc(TEAM_LABEL[e.group] || e.agent_label || "System")}</span><span class="tx ${e.kind === "llm" || e.kind === "turn" || e.kind === "submit" ? "dim" : ""}">${tx}</span>${withMeta ? `<span class="meta">${meta.filter(Boolean).join(" · ")}</span>` : ""}</div>`;
}
function renderLog() {
  const body = $("#logBody");
  const atEnd = body.scrollTop + body.clientHeight >= body.scrollHeight - 24;
  const evs = S.filter ? S.events.filter(e => e.group === S.filter) : S.events;
  body.innerHTML = evs.slice(-500).map(e => evHtml(e)).join("") || `<div class="ev"><span class="tx dim">Events appear here as the agents work.</span></div>`;
  const last = evs[evs.length - 1];
  $("#logLatest").innerHTML = last ? evHtml(last, false) : '<span class="tx dim">Events appear here as the agents work.</span>';
  if (atEnd) body.scrollTop = body.scrollHeight;
  $("#logCount").textContent = S.events.length ? `${evs.length}${S.filter ? "/" + S.events.length : ""} events` : "";
  $("#logFilter").innerHTML = S.filter ? `<span class="fchip">Filtering: ${esc(TEAM_LABEL[S.filter])}<button title="Clear filter" data-clear>×</button></span>` : "";
  const st = S.status;
  $("#logTotals").innerHTML = st ? `<div><span>tokens </span>${int(st.tokens)}</div><div><span>cost </span>${usd(st.cost_usd, 4)}</div><div><span>requests </span>${int(st.requests)}</div>` : "";
}
function renderBusy() {
  $("#progress").classList.toggle("on", S.view === "run" && !!(S.status && !S.status.done));
}
function renderBundle() {
  const b = $("#bundleBtn"), ok = S.runKey && S.results && (S.results.pipeline || S.results.downloads["report.md"]);
  b.classList.toggle("disabled", !ok);
  b.href = ok ? `/api/runs/${S.runKey}/bundle.zip` : "#";
}

/* ---------- drawer (agent panel) ---------- */
function renderDrawer() {
  const dr = $("#drawer");
  if (!S.drawer) return dr.classList.add("hidden");
  const t = S.status && S.status.team.find(x => x.id === S.drawer);
  if (!t) return dr.classList.add("hidden");
  const gs = (S.status.group_stats || {})[t.id] || {};
  const finds = S.results ? S.results.audit.findings.filter(f => (GROUP[f.agent] || "principal") === t.id && !f.technical) : [];
  const tools = Object.entries(gs.tools || {});
  let extra = "";
  if (S.results && t.id === "guard") {
    const b = S.results.kpis.leakage.blocked;
    extra = `<div class="sec"><h6>Blocked columns</h6>${b.length ? b.map(x => `<div class="mini-find"><b class="mono">${esc(x.column)}</b>${esc(x.rationale || "")}</div>`).join("") : "<div class='mini-find'>Nothing was blocked.</div>"}</div>`;
  }
  if (S.results && t.id === "critic") {
    const c = S.results.diagnostics.critic;
    extra = `<div class="sec"><h6>Verdict</h6><div class="mini-find"><b>${esc(c.headline)}</b></div></div>`;
  }
  if (S.results && t.id === "models" && S.results.models.selected_family) {
    extra = `<div class="sec"><h6>Selected model</h6><div class="mini-find"><b>${esc(title(S.results.models.selected_family))}</b>${esc(S.results.models.selection_reason || "")}</div></div>`;
  }
  dr.innerHTML = `<button class="x" data-close>×</button><h3>${esc(t.label)}</h3><div class="mini">${esc(S.plain ? t.plain : t.role)}</div>
    <div class="sec" style="display:flex;gap:8px;flex-wrap:wrap">${chip(t.status, { done: "good", running: "info", warning: "warn", failed: "bad" }[t.status] || "mute")}${t.badge ? chip(t.badge, "warn") : ""}${chip((isNum(t.seconds) ? t.seconds.toFixed(1) : "—") + " s", "mute")}</div>
    <div class="sec team-foot" style="border:0;padding:0;margin-top:14px">
      <div class="mini">LLM requests<b>${int(gs.llm_requests)}</b></div><div class="mini">Cost<b>${usd(gs.cost_usd, 4)}</b></div>
      <div class="mini">Tokens in<b>${int(gs.tokens_in)}</b></div><div class="mini">Tokens out<b>${int(gs.tokens_out)}</b></div></div>
    ${extra}
    <div class="sec"><h6>Tools called</h6>${tools.length ? tools.map(([n, c]) => `<span class="col-tag" style="margin:0 6px 6px 0;display:inline-block">${esc(n)}${c > 1 ? " ×" + c : ""}</span>`).join("") : '<span class="mini">None yet.</span>'}</div>
    <div class="sec"><h6>Findings (${finds.length})</h6>${finds.length ? finds.map(f => `<div class="mini-find"><b>${esc(f.title)}</b><span class="sev-badge ${f.severity}">${esc(f.severity)}</span> ${esc(f.detail).slice(0, 220)}</div>`).join("") : '<span class="mini">This agent wrote no findings.</span>'}</div>`;
  dr.classList.remove("hidden");
}

/* ---------- KPI cards ---------- */
function kpiCard(label, plainLabel, tip, valueHtml, lines, sub) {
  return `<div class="card kpi"><div class="k-top"><span>${esc(label)}</span>${info(tip)}</div>${S.plain ? plainSub(plainLabel) : ""}<div class="k-val">${valueHtml}</div><div class="k-lines">${lines}</div>${sub ? `<div class="k-sub">${sub}</div>` : ""}${plainCap(tip)}</div>`;
}
function renderRunHead() {
  const r = S.results, el = $("#runhead");
  if (!r || S.view !== "run") { el.innerHTML = ""; return; }
  const run = r.run, st = S.status;
  const mode = run.mode === "autopilot"
    ? '<span class="chip info" title="A fixed recipe ran this analysis. No AI was used; every sentence is a template filled with tool results.">Autopilot — no AI reasoning</span>'
    : `<span class="chip mute" title="Language-model agents made the decisions; every number comes from code.">AI agents · ${esc(run.profile || "—")}</span>`;
  const cache = !S.full || run.mode === "autopilot" ? "" : run.llm_cache === false
    ? `<span class="chip good" title="Started from the dashboard without the LLM response cache, so every agent timing, token count and cost shown is real.">● fresh run · no LLM cache</span>`
    : run.llm_cache === true ? `<span class="chip mute" title="Some LLM answers may have come from the development cache, so timings can be shorter than a fresh run.">cached LLM responses</span>` : "";
  const child = r.whatif ? `<button class="chip warn linkchip" data-open-run="${esc(r.whatif.parent_run_id)}" title="A new run made from another one; judged by cross-validation only. Click to open the original.">What-if: ${esc(r.whatif.change || "")} · open original</button>` : "";
  const kids = (r.what_ifs || []).slice(-2).map(k => `<button class="chip info linkchip" data-open-run="${esc(k.run_id)}" title="A what-if run made from this one">what-if: ${esc(k.change)} →</button>`).join("");
  const doc = r.downloads && r.downloads["model_validation.html"]
    ? `<a class="btn small ghost" target="_blank" href="/api/runs/${S.runKey}/validation" title="Everything a reviewer needs to audit this run">Validation doc</a>`
    : `<button class="btn small ghost" disabled title="Written when the run ends (runs made before this feature have none)">Validation doc</button>`;
  el.innerHTML = `<span class="rh-goal" title="${esc(run.goal || "")}">“${esc(run.goal || "")}”</span><span class="rh-meta">${esc(localWhen(run.created_at))}${st && st.state !== "finished" ? ` · ${esc(st.state.replace(/_/g, " "))}` : ""}</span>${mode}${cache}${child}${kids}<span class="spacer"></span><button class="btn small ghost" data-playbooks title="Which playbooks this run used, and why">Playbooks used</button>${doc}<button class="btn small ${S.full ? "ghost" : "primary"}" data-full>${S.full ? "← Simple view" : "Show full analysis"}</button>`;
}
function renderGoalCheck() {
  const el = $("#goalcheck");
  const g = S.results && S.results.kpis.goal_check;
  if (!g || S.view !== "run") { el.innerHTML = ""; return; }
  const KIND = { met: "good", unmet: "bad", not_checked: "warn", not_applicable: "mute" };
  const ICO = { met: "✔", unmet: "✕", not_checked: "…", not_applicable: "–" };
  const state = g.targets.every(t => t.status === "met") ? "good" : g.targets.some(t => t.status === "unmet") ? "bad" : "warn";
  el.innerHTML = `<div class="card goalcard ${state}"><div class="gc-label">Goal check${info(g.tip)}</div><div class="gc-items">${g.targets.map(t => `<span class="gc-item ${KIND[t.status]}"><b>${ICO[t.status]}</b> ${esc(t.text)}</span>`).join("")}</div>${S.plain ? `<div class="gc-plain">${esc(g.tip)}</div>` : ""}</div>`;
}
function renderKpis() {
  const r = S.results;
  const el = $("#kpis");
  renderRunHead(); renderGoalCheck();
  if (!r) { el.innerHTML = [1, 2, 3, 4].map(() => '<div class="skeleton"></div>').join(""); return; }
  if (isClustering(r)) return clusterKpis(r, el);
  const k = r.kpis, c = k.champion, l = k.leakage, f = k.features, cr = k.critic;
  const line = (lab, v) => `<div>${lab} <span class="num">${v}</span></div>`;
  const hib = c.higher_is_better !== false;
  const noIdeas = r.run.mode === "autopilot" && !f.tested;
  el.innerHTML =
    kpiCard("Champion model", "The best predictor", r.tips.kpi_champion,
      `${c.family ? esc(title(c.family)) : DASH}${c.metric_label ? `<small>${esc(c.metric_label)}</small>` : ""}`,
      line(`CV ${esc(c.metric_label || "score")}`, `${metricFmt(c.metric, c.cv_mean)}${isNum(c.cv_mean) && isNum(c.cv_std) ? ` <span style="color:var(--muted)">± ${metricFmt(c.metric, c.cv_std)}</span>` : ""}`) +
      line("Held-out", metricFmt(c.metric, c.test_score)) + line("Dummy baseline", metricFmt(c.metric, c.baseline)),
      c.within_cv_noise == null ? "" : chip(c.within_cv_noise ? "held-out within CV noise" : "held-out outside CV noise", c.within_cv_noise ? "good" : "warn")) +
    kpiCard("Leakage Guard", "Columns that cheat", r.tips.kpi_leakage,
      l.n_blocked == null ? DASH : `${int(l.n_blocked)}<small>blocked</small> <span style="color:var(--muted);font-size:15px;font-weight:500">/ ${int(l.n_clean)} clean</span>`,
      l.blocked.length ? l.blocked.slice(0, 3).map(b => `<div><span class="col-tag">${esc(b.column)}</span> <span class="mini">${b.by === "policy" ? "policy" : "principal"}</span></div>`).join("") : (l.n_blocked === 0 ? "<div>No suspicious columns found</div>" : "<div>Waiting for the audit</div>"),
      l.overridden.length ? chip(`${l.overridden.length} overridden`, "warn") : l.n_blocked != null ? chip(l.n_blocked ? "leak prevented" : "all clear", l.n_blocked ? "warn" : "good") : "") +
    kpiCard("Feature Engineering", "New input ideas", r.tips.kpi_features,
      r.whatif ? "Not re-run" : noIdeas ? "Plain columns" : f.tested == null ? DASH : `${int(f.kept)}<small>kept</small> <span style="color:var(--muted);font-size:15px;font-weight:500">/ ${int(f.rejected)} rejected</span>`,
      r.whatif ? "<div>A what-if keeps the original run's inputs</div>" : noIdeas ? "<div>Autopilot uses your columns as they are; it invents no new inputs</div>" : (f.tested != null && f.kept === 0 ? "<div>No new idea beat the plain features</div>" : line("Gain over plain features", f.gain == null ? DASH : (hib ? "+" : "−") + fmt(Math.abs(f.gain), 4))) + line("Plain baseline CV", fmt(f.baseline_mean)),
      f.tested == null || noIdeas || r.whatif ? "" : chip(f.kept_baseline ? "plain features kept" : "engineered features kept", f.kept_baseline ? "mute" : "good")) +
    kpiCard("Critic", "The reviewer", r.tips.kpi_critic,
      r.whatif ? "Not re-run" : cr.total == null ? DASH : `${int(cr.passed)}<small>/ ${int(cr.total)} checks passed</small>`,
      line("Sign-off", cr.total == null ? DASH : cr.signoff ? "yes" : "no") + line("Brier score", fmt(cr.brier, 4)) + line("Calibration", cr.calibration ? esc(title(cr.calibration).toLowerCase()) : DASH),
      cr.total == null ? "" : chip(cr.signoff ? "signed off" : "not signed off", cr.signoff ? "good" : "bad"));
}

/* ---------- tabs ---------- */
const TAB_NAMES = { diag: ["Agent Diagnostics &amp; Explainability", "Diagnostics"], models: ["Models &amp; Tuning", "Models"] };
const CLUSTER_TAB_NAMES = { diag: ["Segments", "Segments"], models: ["Choosing the number of segments", "Choosing k"] };
function renderTabs() {
  const cl = isClustering(S.results) && S.view === "run";
  for (const [id, names] of Object.entries(cl ? CLUSTER_TAB_NAMES : TAB_NAMES)) {
    const b = document.querySelector(`.tab[data-tab="${id}"]`);
    b.innerHTML = `<span class="l">${names[0]}</span><span class="s">${names[1]}</span>`;
  }
  document.querySelector('.tab[data-tab="code"]').classList.toggle("hidden", cl);
  if (cl && S.tab === "code") S.tab = "diag";
}
function renderPanel() {
  const p = $("#panel");
  const r = S.results;
  document.querySelectorAll(".tab").forEach(b => b.classList.toggle("active", b.dataset.tab === S.tab));
  if (S.view === "eval") return renderEval();
  if (S.view === "playbooks") return renderPlaybooks();
  if (S.view !== "run") return;
  if (!S.full) { if (S.simpleScore && r) renderScore(r, $("#simpleScore")); return; }
  if (!r) { p.innerHTML = waiting("Loading…"); return; }
  const cl = isClustering(r);
  ({ diag: cl ? clusterTab : renderDiag, audit: renderAudit, models: cl ? clusterKTab : renderModels, code: renderCode, report: renderReport, score: renderScore }[S.tab] || renderDiag)(r, p);
}

/* ---------- Human review of the decisions (Phase 6): the run pauses until a person answers ---------- */
const RKIND = { policy_exclusion: ["Policy exclusion", "warn"], principal_exclusion: ["Principal: exclude", "info"], principal_keep: ["Principal: keep", "mute"], override: ["Override", "bad"], note: ["Note", "mute"] };
async function renderReview() {
  const el = $("#review"), st = S.status, key = S.runKey;
  if (!st || st.state !== "awaiting_review") {
    if (S.review && st && st.state !== "awaiting_review") S.review = null;
    el.innerHTML = ""; return;
  }
  if (!S.review) {
    try { S.review = await api(`/api/runs/${key}/review`); } catch (e) { el.innerHTML = waiting(e.message); return; }
    if (key !== S.runKey) return;
  }
  const rv = S.review, ans = S.reviewAns;
  const row = it => {
    const a = ans[it.decision_id] || { action: "approve", reason: "" };
    const over = a.action === "override";
    const [lab, kind] = RKIND[it.kind] || [it.kind, "mute"];
    const effect = { policy_exclusion: "keep the column (override the leakage policy)", principal_exclusion: "keep the column", principal_keep: "exclude the column", note: "reject the note" }[it.kind] || "";
    return `<tr class="${over ? (it.kind === "policy_exclusion" ? "rv-over-red" : "rv-over") : ""}">
      <td>${chip(lab, kind)}</td><td class="mono">${D(it.column)}</td>
      <td>${esc(it.rationale)}${it.evidence.length ? `<div class="mini mono">${esc(it.evidence.join(", "))}</div>` : ""}</td>
      <td class="rv-act">${it.kind === "override" ? '<span class="mini">already an override</span>' : `
        <button class="btn small ${over ? "ghost" : "primary"}" data-rv="${esc(it.decision_id)}" data-act="approve">Approve</button>
        <button class="btn small ${over ? "danger" : "ghost"}" data-rv="${esc(it.decision_id)}" data-act="override" title="${esc(effect)}">Override</button>
        ${over ? `<div class="rv-eff">→ ${esc(effect)}</div>${it.kind === "policy_exclusion" ? `<input class="rv-reason" data-reason="${esc(it.decision_id)}" placeholder="Why keep it? (required; shown in red in the report)" value="${esc(a.reason)}">` : `<input class="rv-reason" data-reason="${esc(it.decision_id)}" placeholder="Reason (optional)" value="${esc(a.reason)}">`}` : ""}`}</td></tr>`;
  };
  const n_over = Object.values(ans).filter(a => a.action === "override").length;
  el.innerHTML = `<div class="card review-card">
    <div class="rv-head"><div><h4>Review the decisions before any model is trained</h4>
      <div class="mini">The run is paused after the Principal's review (target <span class="mono">${esc(rv.target || "—")}</span>). It is saved on disk, so you can come back later, even after a restart. Approve each decision or override it; overriding a policy (leakage) exclusion needs a reason and is shown in red in the report.</div></div>
      <span class="spacer"></span>${chip(`${rv.items.length} decision${rv.items.length === 1 ? "" : "s"} · ${n_over} overridden`, n_over ? "warn" : "good")}</div>
    ${S.reviewErr ? `<ul class="problems">${S.reviewErr.map(p => `<li>${esc(p)}</li>`).join("")}</ul>` : ""}
    <div class="tscroll"><table class="t rv-table"><tr><th>Kind</th><th>Column</th><th>Why (as recorded)</th><th>Your call</th></tr>${rv.items.map(row).join("")}</table></div>
    <div class="rv-foot"><span class="mini">Excluded now: ${rv.excluded_now.length ? rv.excluded_now.map(c => `<span class="col-tag">${esc(c)}</span>`).join(" ") : "none"}</span><span class="spacer"></span>
      <button class="btn primary" id="rvSubmit">${n_over ? "Submit and continue the run" : "Approve all and continue"} ▶</button></div></div>`;
}
async function submitReview() {
  const key = S.runKey, rv = S.review;
  if (!rv) return;
  const actions = rv.items.filter(it => it.kind !== "override").map(it => { const a = S.reviewAns[it.decision_id] || { action: "approve", reason: "" }; return { decision_id: it.decision_id, action: a.action, reason: a.reason || "" }; });
  const btn = $("#rvSubmit"); if (btn) { btn.disabled = true; btn.textContent = "Resuming…"; }
  try {
    const r = await fetch(`/api/runs/${key}/review`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ actions }) });
    const body = await r.json().catch(() => ({}));
    if (!r.ok) { S.reviewErr = (body.detail && body.detail.problems) || [String(body.detail || r.statusText)]; return renderReview(); }
    S.review = null; S.reviewAns = {}; S.reviewErr = null; $("#review").innerHTML = "";
    notice("Review submitted; the run continues.", "ok");
    clearTimeout(S.timer); tick();
  } catch (e) { S.reviewErr = [e.message]; renderReview(); }
}

/* ---------- Score new data (Phase 6): the saved model scores an uploaded file ---------- */
async function renderScore(r, p) {
  const key = S.runKey;
  const done = !!(S.status && S.status.done);
  if (S.card === undefined || S.cardKey !== key || (S.card === null && done && !S.cardDone)) {
    p.innerHTML = waiting("Loading the saved model…");
    S.cardKey = key; S.cardDone = done;
    try { S.card = await api(`/api/runs/${key}/model`); } catch { S.card = null; }
    if (key !== S.runKey || (S.full && S.tab !== "score")) return;
  }
  const c = S.card;
  if (!c) { p.innerHTML = waiting("No saved model yet. The model is saved right after the final evaluation; runs from before Phase 6 have none."); return; }
  const isBin = c.task_type === "binary", isCl = c.task_type === "clustering";
  const feats = c.features.map(f => `<span class="col-tag" title="${esc(f.semantic_type)}">${esc(f.name)}</span>`).join(" ");
  const excl = c.excluded.length ? `<table class="t"><tr><th>Column</th><th>By</th><th>Why</th></tr>${c.excluded.map(e => `<tr><td class="mono">${esc(e.column)}</td><td>${esc(e.by)}</td><td>${esc(e.reason)}</td></tr>`).join("")}</table>` : '<div class="mini">None.</div>';
  const cardBody = isCl ? clusterScoreCard(c) : `<div class="k-lines" style="gap:5px">
      <div>Predicts <b>${esc(c.target)}</b> (${esc(c.task_type)}) with <b>${esc(title(c.family))}</b></div>
      <div>${esc(c.metric)}: CV <span class="num">${metricFmt(c.metric, c.cv_mean)} ± ${metricFmt(c.metric, c.cv_std)}</span> · held-out <span class="num">${metricFmt(c.metric, c.test_score)}</span></div>
      ${isBin ? `<div>Decision: <b>${esc(c.positive_class)}</b> when P(${esc(c.positive_class)}) ≥ <span class="num">${fmt(c.threshold, 2)}</span> <span class="mini">(${esc(c.threshold_source)})</span></div>` : ""}
      <div class="mini">Trained ${esc(localWhen(c.created_at))} on ${int(c.n_train)} rows · data sha256 ${esc((c.training_data_sha256 || "").slice(0, 12))}…</div></div>`;
  const sc = S.scored && S.scored.key === key ? S.scored : null;
  let out = "";
  if (sc && sc.error) {
    out = gcard("The file does not match the model", "Fix these columns and upload again. Extra columns are fine; they are ignored.",
      `<ul class="problems">${(sc.error.problems.length ? sc.error.problems : [sc.error.message]).map(x => `<li>${esc(x)}</li>`).join("")}</ul>`, { cls: "span2 bad" });
  } else if (sc) {
    const d = sc.doc, rep = d.schema_report;
    const reasons = row => row.reasons.map(x => `<span class="chip ${x.shap >= 0 ? "pos" : "neg"}" title="SHAP ${x.shap >= 0 ? "+" : ""}${x.shap.toFixed(3)} (pushes toward ${esc(d.explained_class || "a higher prediction")} when positive)">${esc(x.column ? `${x.column}=${x.value ?? "missing"}` : x.feature)} ${x.shap >= 0 ? "▲" : "▼"}</span>`).join(" ");
    const inCols = c.features.slice(0, 4).map(f => f.name);
    const rows = isCl ? "" : d.rows.map((row, i) => `<tr><td class="r mini">${row.row + 1}</td>
        <td><b>${esc(isBin ? row.decision : (typeof row.prediction === "number" ? metricFmt("rmse", row.prediction) : row.prediction))}</b></td>
        ${d.task_type === "regression" ? "" : `<td class="r num">${pct(row.probability, 1)}</td>`}
        <td>${reasons(row) || DASH}</td>
        ${inCols.map(n => `<td class="mono mini">${D((d.input_preview[i] || {})[n])}</td>`).join("")}</tr>`).join("");
    const head = `<tr><th class="r">#</th><th>${isBin ? "Decision" : "Prediction"}</th>${d.task_type === "regression" ? "" : `<th class="r">${isBin ? `P(${esc(c.positive_class)})` : "Probability"}</th>`}<th>Top reasons (SHAP)</th>${inCols.map(n => `<th>${esc(n)}</th>`).join("")}</tr>`;
    const notes = [...(rep.extra_ignored.length ? [`Ignored extra column(s): ${rep.extra_ignored.join(", ")}`] : []), ...rep.notes];
    out = gcard(`Scored ${int(d.n_rows)} rows`, isCl ? "Each new row is cleaned like the training data and assigned to the nearest segment by the saved model." : "Predictions from the saved model. Reasons are the features that moved each prediction most (SHAP), for up to 200 rows.",
      `<div class="codebar"><span>${esc(d.summary)}</span><span class="spacer"></span><a class="btn small" href="${esc(d.download_url)}" download>⬇ Download scored CSV</a></div>
       ${notes.length ? `<div class="mini" style="margin:6px 0">${notes.map(esc).join(" · ")}</div>` : ""}
       ${isCl ? clusterScored(c, d) : `<div class="tscroll"><table class="t">${head}${rows}</table></div>`}${d.n_rows > d.preview_rows ? `<div class="mini">Showing ${int(d.preview_rows)} of ${int(d.n_rows)} rows; the download has all of them.</div>` : ""}`,
      { cls: "span2", plain: "What the model says about each new row" });
  }
  p.innerHTML = `<div class="grid2">
      ${gcard("Saved model", isCl ? "The preprocessing and clustering fitted on every row, saved with skops, plus its model card." : "The pipeline the final evaluation refit on all training rows, saved with skops, plus its model card.", cardBody, { plain: "The model you can reuse" })}
      ${gcard("Score a new file", `Upload rows with the same columns as the training data${isCl ? "" : " (the target column is optional)"}. They are cleaned exactly like the training upload.`,
        `<div class="k-lines" style="gap:8px"><div><button class="btn primary small" id="scoreBtn">Upload CSV to score</button> <input type="file" id="scoreFile" accept=".csv,.tsv,.parquet,.xlsx,.xls" hidden> <span class="mini" id="scoreMsg"></span></div>
         <div class="mini">Needs: ${feats}</div></div>`, { plain: "Use the model on new rows" })}
      ${gcard("Columns the model does not use", "Excluded by the leakage policy, the Principal, a reviewer, or skipped by the feature pipeline.", excl, { cls: "span2" })}
      ${out}
    </div>`;
  $("#scoreBtn").onclick = () => $("#scoreFile").click();
  $("#scoreFile").onchange = e => scoreUpload(e.target.files[0]);
}
async function scoreUpload(file) {
  if (!file) return;
  const key = S.runKey;
  $("#scoreMsg").textContent = `Scoring ${file.name}…`;
  const fd = new FormData(); fd.set("file", file);
  try {
    const r = await fetch(`/api/runs/${key}/predict`, { method: "POST", body: fd });
    const body = await r.json();
    S.scored = r.ok ? { key, doc: body } : { key, error: (body.detail && body.detail.problems) ? body.detail : { message: String(body.detail || r.statusText), problems: [] } };
  } catch (e) { S.scored = { key, error: { message: e.message, problems: [] } }; }
  if (key === S.runKey) renderPanel();
}

function renderDiag(r, p) {
  const d = r.diagnostics, sh = d.shap, cr = d.critic;
  const cls = { signed_off: "good", reopened: "warn", blocked: "bad", pending: "warn" }[cr.verdict];
  const ico = { signed_off: "✔", reopened: "↺", blocked: "⛔", pending: "⏳" }[cr.verdict];
  const pts = [...cr.notes.map(n => `<li><b>${esc(n.title)}.</b> ${esc(n.detail)}</li>`), ...cr.failed_checks.map(n => `<li>${n.critical ? "<b>Critical check failed:</b> " : "Note: "}${esc(n.title)}. ${esc(n.detail)}</li>`)];
  const callout = `<div class="callout ${cls} span2"><div class="c-ico">${ico}</div><div><h4>Critic recommendation · ${esc(cr.headline)}${info("The Critic reviews the whole run before the held-out data is touched and either signs off, sends a step back, or blocks.")}</h4>${pts.length ? `<ul>${pts.slice(0, 3).join("")}</ul>` : "<p>No notes yet.</p>"}</div></div>`;
  const curves = d.curves;
  const ci = Math.min(S.curveIdx, Math.max(curves.length - 1, 0));
  const cv = curves[ci];
  const seg = curves.length > 1 ? `<span class="legend" style="margin:0">${curves.map((c, i) => `<button class="btn small ${i === ci ? "accent" : "ghost"}" data-curve="${i}">${esc(c.param)}</button>`).join("")}</span>` : "";
  const tuneTip = cv ? cv.tip || "" : "A validation curve shows how the score changes as one setting grows, so we can pick the simplest setting that is good enough.";
  const optuna = d.optuna;
  const local = sh.local || [];
  const target = r.run.dataset.target;
  const toward = sh.class_label != null ? `${target ? esc(target) + " = " : ""}${esc(sh.class_label)}` : target ? `higher ${esc(target)}` : "a higher prediction";
  const shapLegend = `<div class="legend shap-legend"><span><i style="background:var(--pos)"></i><b>red</b> = pushes the prediction up (toward <span class="mono">${toward}</span>)</span><span><i style="background:var(--neg)"></i><b>blue</b> = pushes it down</span><span><i style="background:#4a5578"></i>grey = no clear direction</span><span class="mini">direction is for higher values of the feature</span></div>`;
  const champ = r.models.selected_family;
  const treeNote = cv && champ && !TREES.includes(champ) && TREES.includes(cv.family)
    ? `<div class="tune-note span2">ⓘ Tuning diagnostics shown for the best tree model (${esc(lower(title(cv.family)))}); the simpler ${esc(lower(title(champ)))} model still won on cross-validation.</div>` : "";
  p.innerHTML = `<div class="grid2">
    ${gcard(sh.method === "permutation" ? "Feature importance (permutation; SHAP did not run)" : "Global feature importance (SHAP)", r.tips.chart_shap, sh.features.length ? `${shapLegend}<div id="c_shap" class="chart tall"></div>` : waiting("Appears when the Explainer finishes."), { plain: "What drives the predictions", sub: sh.class_label != null ? `Explaining the model's score for class <span class="mono">${esc(sh.class_label)}</span>` : "" })}
    ${gcard("Why individual predictions came out as they did", "Each line explains one held-out-in-fold row: which inputs pushed its score toward or away from the outcome. Values come from the SHAP tool.", local.length ? local.slice(0, 3).map(x => `<div class="sev local"><div><h5>Row ${esc(x.row_index)}</h5><p>${esc(x.sentence)}</p></div></div>`).join("") : waiting("Appears when the Explainer finishes."), { plain: "Examples, in words", noCap: true })}
    ${treeNote}
    ${gcard("Validation curve", tuneTip, cv ? `<div id="c_curve" class="chart tall"></div>${cv.tip ? `<div class="reco"><b>Recommendation:</b> ${esc(cv.tip)}</div>` : ""}${cv.reason ? `<div class="mini" style="margin-top:8px">${esc(cv.reason)}</div>` : ""}` : waiting("Appears when the Model Builder has tuned the model."), { plain: "How complex should the model be?", right: seg, noCap: true, sub: cv ? `${esc(title(cv.family))} · ${esc(cv.param)} · ★ = recommended` : "" }) }
    ${gcard("Optuna search history", r.tips.chart_optuna, optuna && optuna.history_figure ? `<div id="c_optuna" class="chart tall"></div>${optuna.note ? `<div class="mini">${esc(optuna.note)}</div>` : ""}` : waiting("Appears after the tuning step."), { plain: "Automatic settings search", sub: optuna ? `${esc(title(optuna.family || "") || "")}${optuna.family ? " · " : ""}${int(optuna.n_complete)} finished · ${int(optuna.n_pruned)} stopped early · best ${esc(optuna.metric || "")} <span class="mono">${fmt(optuna.best_cv_mean)}</span>` : "" })}
    ${callout}
  </div>`;
  if (sh.features.length) plot("c_shap", [{ type: "bar", orientation: "h", y: sh.features.map(x => x.feature).reverse(), x: sh.features.map(x => x.mean_abs_shap).reverse(), marker: { color: sh.features.map(x => (x.direction == null ? "#4a5578" : x.direction > 0 ? "#ff6b6b" : "#5aa2ff")).reverse() }, customdata: sh.features.map(x => [x.share, x.direction]).reverse(), hovertemplate: "<b>%{y}</b><br>mean |SHAP| %{x:.4f}<br>share %{customdata[0]:.1%}<br>direction %{customdata[1]:.2f}<extra></extra>" }],
    baseLayout({ showlegend: false, margin: { l: 150, r: 14, t: 6, b: 40 }, xaxis: axis({ title: { text: "mean |SHAP| (average influence)", font: { size: 11.5, color: "#8e97b5" } } }), yaxis: axis({ automargin: true, gridcolor: "rgba(0,0,0,0)" }), bargap: 0.35 }));
  if (cv) drawCurve(cv);
  if (optuna && optuna.history_figure) plotFig("c_optuna", optuna.history_figure);
}
function drawCurve(c) {
  const x = c.values, lo = c.cv_mean.map((m, i) => (isNum(c.cv_se[i]) ? m - c.cv_se[i] : m)), hi = c.cv_mean.map((m, i) => (isNum(c.cv_se[i]) ? m + c.cv_se[i] : m));
  const data = [
    { x: [...x, ...[...x].reverse()], y: [...hi, ...[...lo].reverse()], fill: "toself", fillcolor: "rgba(139,123,255,.16)", line: { width: 0 }, hoverinfo: "skip", showlegend: false },
    { x, y: c.train_mean, name: "training score", mode: "lines+markers", line: { color: "#7e89ad", width: 2, dash: "dot" }, marker: { size: 6 } },
    { x, y: c.cv_mean, name: "cross-validated score", mode: "lines+markers", line: { color: "#8b7bff", width: 2.5 }, marker: { size: 7 } },
  ];
  if (c.recommended_value != null && c.recommended_score != null) data.push({ x: [c.recommended_value], y: [c.recommended_score], name: "recommended", mode: "markers", marker: { symbol: "star", size: 17, color: "#f5b544", line: { color: "#0a0e19", width: 2 } }, hovertemplate: `recommended ${esc(c.param)} = ${c.recommended_value}<br>score ${fmt(c.recommended_score, 4)}<extra></extra>` });
  if (c.best_value != null && c.best_score != null && c.best_value !== c.recommended_value) data.push({ x: [c.best_value], y: [c.best_score], name: "highest score", mode: "markers", marker: { symbol: "circle-open", size: 13, color: "#3ecf8e", line: { width: 2, color: "#3ecf8e" } } });
  for (const tr of data) tr.cliponaxis = false;  // a marker on the edge is drawn whole
  // y-axis padding (presentation only): the CV band and the star never touch the plot edge
  const ys = [...c.train_mean, ...lo, ...hi, c.recommended_score, c.best_score].filter(isNum);
  let yaxisRange;
  if (ys.length) {
    const mn = Math.min(...ys), mx = Math.max(...ys), span = mx - mn;
    const pad = Math.max(span * 0.14, Math.abs(mx) * 0.004, 1e-3);
    yaxisRange = [mn - pad, mx + pad];
  }
  plot("c_curve", data, baseLayout({ xaxis: axis({ title: { text: c.param, font: { size: 11.5, color: "#8e97b5" } }, type: "category" }), yaxis: axis({ title: { text: c.metric || "score", font: { size: 11.5, color: "#8e97b5" } }, range: yaxisRange, autorange: !yaxisRange }) }));
}

function renderAudit(r, p) {
  const a = r.audit;
  const order = { critical: 0, high: 1, medium: 2, low: 3, info: 4 };
  const sorted = [...a.findings].sort((x, y) => order[x.severity] - order[y.severity]);
  const finds = sorted.filter(f => !f.technical), tech = sorted.filter(f => f.technical);
  const one = f => `<div class="sev ${f.severity}"><div style="flex:1;min-width:0"><div style="display:flex;gap:8px;align-items:center;margin-bottom:4px"><span class="sev-badge ${f.severity}">${esc(f.severity)}</span><h5 style="margin:0">${esc(f.title)}</h5></div><p>${esc(f.detail)}</p><div class="meta"><span>${esc(f.agent_label)}</span>${f.columns.map(c => `<span class="col-tag">${esc(c)}</span>`).join("")}</div></div></div>`;
  const techHtml = tech.length ? `<details class="tech-notes"><summary>Technical notes <span class="mini">(${tech.length})</span> <span class="mini">· about the run's own bookkeeping, not the data or the model</span></summary>${tech.map(one).join("")}</details>` : "";
  const findHtml = (finds.length ? finds.map(one).join("") : waiting("Findings appear as the Data Auditor reports.")) + techHtml;
  const kindChip = d => ({ policy: chip("policy", "warn"), principal: chip("principal", "info"), override: chip("override", "bad") }[d.kind] || chip(d.kind));
  const dec = a.decisions.length ? `<table class="t"><tr><th>Column</th><th>Action</th><th>By</th><th>Status</th></tr>${a.decisions.map(d => `<tr><td><span class="col-tag">${D(d.column)}</span><div class="mini" style="margin-top:4px">${esc(d.rationale).slice(0, 190)}</div></td><td>${esc(title(d.action))}</td><td>${kindChip(d)}</td><td>${chip(d.status, d.status === "approved" ? "good" : "mute")}</td></tr>`).join("")}</table>` : `<div class="mini">No exclusion decisions: nothing needed to be blocked.</div>`;
  const ls = a.leak_screen;
  const noLeak = isClustering(r) ? '<div class="mini">There is no target column, so no column can give an answer away.</div>' : waiting("Appears after the audit.");
  const leak = ls ? `<table class="t"><tr><th>Column</th><th>Alone predicts target (${esc(ls.metric)})</th></tr>${ls.rows.map(x => `<tr><td><span class="col-tag">${esc(x.column)}</span></td><td><div class="bar-cell"><div class="track"><i class="${x.severity ? "hot" : ""}" style="width:${isNum(x.cv_score) ? Math.max(0, Math.min(1, x.cv_score)) * 100 : 0}%"></i></div><span class="num">${fmt(x.cv_score, 3)}</span>${x.severity ? chip(x.severity, "bad") : ""}</div></td></tr>`).join("")}</table><div class="mini" style="margin-top:6px">Chance level is ${fmt(ls.rows[0] ? ls.rows[0].chance : null, 2)}; thresholds: high ${fmt(ls.high_threshold, 2)}, critical ${fmt(ls.critical_threshold, 2)}.</div>` : noLeak;
  const pr = a.profile;
  const prof = pr ? `<div class="mini" style="margin-bottom:8px"><span class="num">${int(pr.n_rows)}</span> rows × <span class="num">${int(pr.n_cols)}</span> columns · ${Object.entries(pr.type_counts).map(([k, v]) => `${v} ${k}`).join(", ")} · missing cells <span class="num">${pct(pr.pct_missing_cells, 1)}</span></div>
    <table class="t"><tr><th>Column</th><th>Type</th><th class="r">Missing</th><th class="r">Unique</th><th class="r">Mean / top value</th></tr>${pr.columns.map(c => `<tr><td><span class="col-tag">${esc(c.name)}</span></td><td>${esc(c.type)}</td><td class="r num">${pct(c.pct_missing, 1)}</td><td class="r num">${int(c.n_unique)}</td><td class="r num">${c.numeric ? fmt(c.numeric.mean, 2) : c.top_values && c.top_values[0] ? esc(c.top_values[0].value) : "—"}</td></tr>`).join("")}</table>` : waiting("Appears after profiling.");
  p.innerHTML = `<div class="grid2" style="grid-template-columns:1.1fr 1fr">
    <div>${gcard("Findings", r.tips.kpi_leakage, findHtml, { plain: "Problems the auditor spotted", cls: "", noCap: false })}</div>
    <div style="display:grid;gap:14px;align-content:start">
      ${gcard("Decisions", "Who decided to exclude a column: the code policy (a guarantee based on tool evidence), the Principal agent, or an explicit override.", dec, { plain: "What we did about it" })}
      ${gcard("Leakage screen", isClustering(r) ? "" : "Each column is used ALONE to predict the target. A column that alone is nearly perfect is almost certainly leaking the answer.", leak, { plain: "Can one column give away the answer?" })}
      ${gcard("Data profile", "A summary of every column: its type, how much is missing and how many different values it has.", prof, { plain: "What the data looks like" })}
    </div></div>`;
}

function renderModels(r, p) {
  const m = r.models;
  const rows = m.rows || [];
  const lb = rows.length ? `<table class="t"><tr><th>#</th><th>Model</th><th class="r">CV ${esc(m.metric_label)}</th><th class="r">± std</th><th class="r">Train</th><th class="r">Features</th><th class="r">Fit s</th></tr>${rows.map(x => `<tr class="${x.family === m.selected_family && x.rank === (rows.find(y => y.family === m.selected_family) || {}).rank ? "sel" : ""}"><td class="num">${x.rank}</td><td>${esc(x.label || title(x.family))}${x.within_one_se_of_best ? ' <span class="chip info">within noise of best</span>' : ""}</td><td class="r num">${metricFmt(m.metric, x.mean)}</td><td class="r num">${metricFmt(m.metric, x.std)}</td><td class="r num">${metricFmt(m.metric, x.train_mean)}</td><td class="r num">${int(x.n_features_out)}</td><td class="r num">${fmt(x.fit_seconds, 1)}</td></tr>`).join("")}</table><div class="mini" style="margin-top:8px">${esc(m.selection_reason || "")}</div><div id="c_lb" class="chart short"></div>` : waiting("Appears when the Model Builder has compared models.");
  const diag = (obj, id, t, sub, plain, tipKey) => (obj ? gcard(t, obj.tip, `<div id="${id}" class="chart"></div>`, { plain, sub }) : "");
  const lc = m.learning_curve, th = m.threshold, ca = m.calibration;
  const thr = th ? `<div class="slider-row"><span class="mini">threshold</span><input type="range" id="thrRange" min="0" max="${th.points.length - 1}" step="1" value="${thrIndex(th)}"><button class="btn small ghost" id="thrReset">Use suggested</button></div><div id="c_thr" class="chart short"></div><div class="thr-read" id="thrRead"></div>${th.target_kind ? `<div class="reco" style="margin-top:8px"><b>Goal:</b> ${esc(th.target_kind)} ≥ ${pct(th.target_value)} — ${th.target_met ? "met" : "not met"}. ${esc(th.recommended_reason)}</div>` : `<div class="reco" style="margin-top:8px">${esc(th.recommended_reason)}</div>`}` : "";
  p.innerHTML = `<div class="grid2">
    ${gcard("Leaderboard", m.leaderboard_tip, lb, { plain: "Which model won", cls: "span2" })}
    ${diag(m.roc, "c_roc", "ROC curve (out-of-fold)", "", "Catching real cases vs false alarms")}
    ${diag(m.confusion, "c_cm", "Confusion matrix (out-of-fold)", "", "Right and wrong calls")}
    ${diag(m.residuals, "c_res", "Residuals (out-of-fold)", "", "How far off the predictions are")}
    ${lc ? gcard("Learning curve", m.learning_curve.tip, `<div id="c_lc" class="chart"></div>`, { plain: "Would more data help?", sub: lc.still_improving != null ? (lc.still_improving ? chip("still improving with more data", "info") : chip("plateaued", "mute")) : "" }) : ""}
    ${ca ? gcard("Calibration", ca.tip, `<div id="c_cal" class="chart"></div><div class="thr-read" style="grid-template-columns:repeat(3,1fr)"><div>Brier score<b>${fmt(ca.brier, 4)}</b></div><div>No-skill reference<b>${fmt(ca.brier_reference, 4)}</b></div><div>Avg. gap<b>${pct(ca.ece, 1)}</b></div></div>`, { plain: "Can we trust the percentages?", sub: chip(String(ca.verdict).replace(/_/g, " "), ca.verdict === "well_calibrated" ? "good" : ca.verdict === "poorly_calibrated" ? "bad" : "warn") }) : ""}
    ${th ? gcard("Threshold analysis", th.tip, thr, { plain: "How sure before we flag a case?", cls: "span2", sub: `Binary classifier · positive class <span class="mono">${esc(th.positive_class)}</span> · ${int(th.n_rows)} out-of-fold rows · ${pct(th.positive_rate, 1)} positive` }) : ""}
  </div>${!m.roc && !m.confusion && !m.residuals && !lc ? waiting("Diagnostic charts appear after tuning.") : ""}`;
  if (rows.length) plot("c_lb", [{ type: "bar", orientation: "h", y: rows.map(x => (x.label || title(x.family)) + " #" + x.rank).reverse(), x: rows.map(x => x.mean).reverse(), error_x: { type: "data", array: rows.map(x => x.std).reverse(), color: "#8e97b5", thickness: 1.5 }, marker: { color: rows.map(x => (x.family === m.selected_family ? "#8b7bff" : x.family === "dummy" ? "#3a4363" : "#5a6a9e")).reverse() }, hovertemplate: "%{y}<br>%{x:.4f}<extra></extra>" }], baseLayout({ showlegend: false, margin: { l: 130, r: 14, t: 6, b: 38 }, xaxis: axis({ title: { text: `${m.metric_label} (${m.higher_is_better === false ? "lower" : "higher"} is better)`, font: { size: 11.5, color: "#8e97b5" } } }), yaxis: axis({ gridcolor: "rgba(0,0,0,0)" }), bargap: 0.4 }));
  if (m.roc) plotFig("c_roc", m.roc.figure);
  if (m.confusion) plotFig("c_cm", m.confusion.figure);
  if (m.residuals) plotFig("c_res", m.residuals.figure);
  if (lc) plotFig("c_lc", lc.figure);
  if (th) { drawThreshold(th); }
  if (ca) plot("c_cal", [{ x: [0, 1], y: [0, 1], mode: "lines", name: "perfectly calibrated", line: { color: "#566080", dash: "dash" } }, { x: ca.bins.map(b => b.mean_predicted), y: ca.bins.map(b => b.observed_rate), mode: "lines+markers", name: "model", line: { color: "#8b7bff", width: 2.5 }, marker: { size: ca.bins.map(b => 7 + Math.min(10, b.count / 60)), color: "#8b7bff", line: { color: "#0a0e19", width: 2 } }, customdata: ca.bins.map(b => b.count), hovertemplate: "predicted %{x:.2f}<br>observed %{y:.2f}<br>%{customdata} rows<extra></extra>" }],
    baseLayout({ xaxis: axis({ range: [0, 1], title: { text: "predicted probability", font: { size: 11.5, color: "#8e97b5" } } }), yaxis: axis({ range: [0, 1.02], title: { text: "observed share", font: { size: 11.5, color: "#8e97b5" } } }) }));
}
function thrIndex(th) { if (S.thr != null) return S.thr; const i = th.points.findIndex(p => p.threshold === th.recommended.threshold); return i < 0 ? 49 : i; }
function drawThreshold(th) {
  const xs = th.points.map(p => p.threshold);
  plot("c_thr", [
    { x: xs, y: th.points.map(p => p.precision), name: "precision", mode: "lines", line: { color: "#6ea8ff", width: 2.5 }, connectgaps: false },
    { x: xs, y: th.points.map(p => p.recall), name: "recall", mode: "lines", line: { color: "#ff8a6b", width: 2.5 } },
    { x: xs, y: th.points.map(p => p.f1), name: "F1", mode: "lines", line: { color: "#3ecf8e", width: 2, dash: "dot" } },
  ], baseLayout({ xaxis: axis({ title: { text: "threshold", font: { size: 11.5, color: "#8e97b5" } } }), yaxis: axis({ range: [0, 1.02] }), shapes: [thrShape(th, thrIndex(th)), { type: "line", x0: th.recommended.threshold, x1: th.recommended.threshold, y0: 0, y1: 1, line: { color: "#f5b544", width: 1.5, dash: "dash" } }], margin: { l: 44, r: 14, t: 10, b: 38 } }));
  thrReadout(th);
}
function thrShape(th, i) { const x = th.points[i].threshold; return { type: "line", x0: x, x1: x, y0: 0, y1: 1, line: { color: "#e7ebf7", width: 2 } }; }
function thrReadout(th) {
  const pt = th.points[thrIndex(th)];
  $("#thrRead").innerHTML = `<div>Threshold<b>${fmt(pt.threshold, 2)}</b></div><div>Precision<b>${pct(pt.precision)}</b></div><div>Recall<b>${pct(pt.recall)}</b></div><div>Flagged<b>${int(pt.n_flagged)} <span style="font-size:12px;color:var(--muted)">(${pct(pt.share_flagged)})</span></b></div>
  <div style="grid-column:1/-1;font-size:12.5px;color:var(--text2)" class="plain-line">At ${fmt(pt.threshold, 2)} the model flags ${int(pt.n_flagged)} of ${int(th.n_rows)} rows. ${pt.precision == null ? "Nothing is flagged." : `${pct(pt.precision)} of the flagged rows are real cases, and it finds ${pct(pt.recall)} of all real cases.`}</div>`;
}

function renderCode(r, p) {
  const pl = r.pipeline;
  if (!pl) { p.innerHTML = waiting("The pipeline code is generated once a model has been selected."); return; }
  p.innerHTML = `<div class="codebar"><span class="cmd">${esc(pl.command || "python pipeline.py --data data.csv")}</span><span class="spacer"></span>
      <span class="mini">${esc(pl.source)}</span>
      <button class="btn small" id="copyCode">Copy</button><a class="btn small ghost" href="/api/runs/${S.runKey}/artifacts/pipeline.py" download="pipeline.py">Download pipeline.py</a><a class="btn small ghost" href="/api/runs/${S.runKey}/artifacts/requirements.txt" download="requirements.txt">requirements.txt</a></div>
    <pre class="code"><code id="codeBlock" class="language-python"></code></pre>
    ${S.plain ? plainCap("This is a complete Python script that rebuilds the same model from the original file, so anyone can re-run the analysis and check the score without this tool.") : ""}`;
  const el = $("#codeBlock");
  el.textContent = pl["pipeline.py"];
  if (window.hljs) hljs.highlightElement(el);
  $("#copyCode").onclick = async e => {
    try { await navigator.clipboard.writeText(pl["pipeline.py"]); } catch { const ta = document.createElement("textarea"); ta.value = pl["pipeline.py"]; document.body.appendChild(ta); ta.select(); document.execCommand("copy"); ta.remove(); }
    e.target.textContent = "Copied ✓"; setTimeout(() => (e.target.textContent = "Copy"), 1600);
  };
}

function renderReport(r, p) {
  const md = r.report.markdown;
  if (!md) { p.innerHTML = waiting("The report is written at the end of the run."); return; }
  p.innerHTML = `<div class="codebar"><span class="spacer"></span>${r.report.has_html ? `<a class="btn small" target="_blank" href="/api/runs/${S.runKey}/report">Open full report with charts ↗</a>` : ""}<a class="btn small ghost" href="/api/runs/${S.runKey}/report?format=md" download="report.md">Download .md</a></div><div class="card" style="padding:22px 30px"><div class="prose">${window.marked ? marked.parse(md) : esc(md)}</div></div>`;
}

async function renderEval() {
  const p = $("#panel");
  if (S.avp === undefined) { try { S.avp = await api("/api/evals/autopilot-vs-agents"); } catch { S.avp = null; } }
  if (!S.evals) { p.innerHTML = waiting("Loading evaluations…"); try { S.evals = await api("/api/evals"); } catch (e) { p.innerHTML = waiting(e.message); return; } }
  const withCard = S.evals.filter(e => e.has_scorecard);
  if (!withCard.length) { p.innerHTML = autopilotCompare() + waiting("No evaluation scorecards found. Run scripts/run_evals.py to create one."); return; }
  if (!S.evalId) S.evalId = (withCard.find(e => e.eval_id === "phase4b") || withCard[withCard.length - 1]).eval_id;
  if (!S.evalData || S.evalData.eval_id !== S.evalId) { try { S.evalData = await api(`/api/evals/${S.evalId}`); } catch (e) { p.innerHTML = waiting(e.message); return; } }
  if (S.compare === null) { const a = withCard.find(e => e.eval_id === "phase4"), b = withCard.find(e => e.eval_id === "phase4b"); S.compare = a && b ? await api("/api/evals/compare?a=phase4&b=phase4b").catch(() => false) : false; }
  if (S.view !== "eval") return;
  const sc = S.evalData;
  const profs = Object.entries(sc.profiles || {});
  const keys = [["n_runs", "Runs", int], ["detection_recall", "Problems detected", pct], ["leaks_excluded_rate", "Leaks excluded", pct], ["decision_accuracy", "Decisions correct", pct], ["verify_pass_rate", "Numbers verified", pct], ["signoff_rate", "Critic sign-off", pct], ["within_noise_rate", "Held-out within noise", pct], ["tool_error_rate", "Tool error rate", pct], ["cost_usd_per_run", "Cost / run", v => usd(v, 4)], ["seconds_per_run", "Seconds / run", v => fmt(v, 0)]];
  const table = `<table class="t"><tr><th>Metric</th>${profs.map(([n]) => `<th class="r">${esc(n)}</th>`).join("")}</tr>${keys.map(([k, lab, f]) => `<tr><td>${lab}</td>${profs.map(([, v]) => `<td class="r num">${f(v[k])}</td>`).join("")}</tr>`).join("")}</table>`;
  const dm = sc.detection_matrix;
  const matrix = dm ? `<table class="t"><tr><th>Planted problem</th><th>Kind</th>${dm.profiles.map(n => `<th class="r">${esc(n)}</th>`).join("")}</tr>${dm.problems.map(pr => `<tr><td class="mono" style="font-size:12px">${esc(pr)}</td><td>${esc((dm.kinds[pr] || "").replace(/_/g, " "))}</td>${dm.profiles.map(n => { const c = (dm.cells[pr] || {})[n]; return `<td class="r">${c ? chip(`${c.detected}/${c.n}`, c.detected === c.n ? "good" : c.detected ? "warn" : "bad") : '<span class="dash">—</span>'}</td>`; }).join("")}</tr>`).join("")}</table>` : "";
  const nv = (sc.naive_comparison || []).length ? `<table class="t"><tr><th>Dataset</th><th>Metric</th><th class="r">Ours CV</th><th class="r">Ours held-out</th><th class="r">Naive CV</th><th class="r">Naive held-out</th><th class="r">Naive inflation</th></tr>${sc.naive_comparison.map(x => `<tr><td>${esc(x.dataset)} ${x.leaky ? chip("leaky", "warn") : ""}</td><td>${esc(x.metric)}</td><td class="r num">${metricFmt(x.metric, x.ours_cv)}</td><td class="r num">${metricFmt(x.metric, x.ours_test)}</td><td class="r num">${metricFmt(x.metric, x.naive_cv)}</td><td class="r num">${metricFmt(x.metric, x.naive_test)}</td><td class="r num">${x.leaky ? metricFmt(x.metric, x.cv_inflation) : "—"}</td></tr>`).join("")}</table>` : "";
  const cmp = S.compare;
  const cmpFmt = (u, v) => (v == null ? "—" : u === "pct" ? pct(v) : u === "usd" ? usd(v, 4) : u === "sec" ? fmt(v, 0) : int(v));
  const compare = cmp ? `<table class="t"><tr><th>Metric</th><th class="r">phase4 <span class="mini">(${int(cmp.a.n_runs)} runs)</span></th><th class="r">phase4b <span class="mini">(${int(cmp.b.n_runs)} runs)</span></th><th></th></tr>${cmp.rows.map(x => `<tr><td>${esc(x.label)}</td><td class="r num">${cmpFmt(x.unit, x.a)}</td><td class="r num">${cmpFmt(x.unit, x.b)}</td><td>${x.better ? chip(x.better === "b" ? "phase4b better" : "phase4 better", x.better === "b" ? "good" : "warn") : ""}</td></tr>`).join("")}</table><div class="mini" style="margin-top:6px">Profile: ${esc(cmp.profile)}. Different run counts, so compare rates, not totals.</div>` : "";
  p.innerHTML = `<div style="display:flex;align-items:center;gap:12px;margin-bottom:14px"><span class="mini">Evaluation</span><select class="select" id="evalSel">${withCard.map(e => `<option value="${esc(e.eval_id)}" ${e.eval_id === S.evalId ? "selected" : ""}>${esc(e.eval_id)} · ${int(e.n_runs)} runs · ${usd(e.total_cost_usd, 2)}</option>`).join("")}</select><span class="mini">generated ${esc((sc.generated || "").slice(0, 16).replace("T", " "))}</span></div>
    ${autopilotCompare()}
    <div class="grid2">
      ${gcard("Scorecard headline", "A one-glance summary of how the agent team did across the benchmark datasets, which have planted problems with known answers.", `<div class="k-lines" style="gap:6px">${((sc.headline || {}).lines || []).map(l => `<div>• ${esc(l)}</div>`).join("")}</div>`, { plain: "How well did the team do?", cls: "span2" })}
      ${gcard("Per-profile results", "Each column is one model setup (which LLM runs the agents).", table, { plain: "Results by setup" })}
      ${gcard("Planted-problem detection", "Each dataset hides a known problem (a leaky column, duplicates...). This shows how many planted problems were found.", matrix, { plain: "Did it find the hidden problems?" })}
      ${cmp ? gcard("phase4 vs phase4b (leak guard)", "Phase 4b added a code-enforced leak guard after Phase 4 showed that an LLM alone sometimes missed excluding a leaky column.", compare, { plain: "Before and after the leak guard", cls: "span2" }) : ""}
      ${nv ? gcard("Versus a naive AutoML baseline", "A naive model trained on every column looks great on leaky data because it uses the leaked column. That inflated score is what the guard prevents.", nv, { plain: "Why the honest score is lower", cls: "span2" }) : ""}
    </div>`;
  $("#evalSel").onchange = e => { S.evalId = e.target.value; S.evalData = null; renderEval(); };
}

/* ---------- which screen is showing ---------- */
function renderLayout() {
  const v = S.view, run = v === "run", full = run && S.full;
  const running = run && !!(S.status && (!S.status.done || S.status.state === "awaiting_review"));  // paused is not finished
  $("#welcome").classList.toggle("hidden", v !== "welcome");
  $("#setup").classList.toggle("hidden", v !== "setup");
  $("#dash").classList.toggle("hidden", !(run || v === "eval" || v === "playbooks"));
  $("#team").classList.toggle("hidden", !full);
  $("#logWrap").classList.toggle("hidden", !(full || running));
  for (const id of ["runhead", "kpis", "goalcheck", "handled", "review"]) $("#" + id).classList.toggle("hidden", !run);
  const failed = run && S.status && S.status.state === "failed";
  if (run && !full && (running || failed)) { $("#kpis").classList.add("hidden"); $("#goalcheck").classList.add("hidden"); }
  $("#friendly").classList.toggle("hidden", !(run && !full));
  $("#simple").classList.toggle("hidden", !(run && !full) || running || !!failed);
  $("#tabs").classList.toggle("hidden", !full);
  $("#panel").classList.toggle("hidden", !(full || v === "eval" || v === "playbooks"));
  $("#newBtn").classList.toggle("hidden", v === "welcome");
  document.body.classList.toggle("full", full);
}
function render() {
  renderLayout(); renderTabs(); renderPill(); renderBusy(); renderPast(); syncChat(); renderChat();
  if (S.view === "welcome") return renderWelcome();
  if (S.view === "setup") return renderSetup();
  if (S.view === "eval" || S.view === "playbooks") return renderPanel();
  renderTeam(); renderLog(); renderKpis(); renderHandled(); renderFriendly(); renderSimple(); renderBundle(); renderDrawer(); renderPanel();
}
/* leave the current run (polling stops; the run itself keeps going on the server) */
function leaveRun(view) {
  clearTimeout(S.timer);
  Object.assign(S, { view, runKey: null, status: null, results: null, events: [], seen: new Set(), filter: null, drawer: null, review: null });
  $("#review").innerHTML = ""; $("#panel").innerHTML = ""; $("#simple").innerHTML = ""; $("#handled").innerHTML = "";
  renderDrawer();
}
function goHome() { leaveRun("welcome"); S.flow = null; S.samplesOpen = false; notice(""); history.replaceState(null, "", location.pathname); loadRuns(); render(); }
function openEval() { leaveRun("eval"); notice(""); render(); }
function setFull(on) {
  S.full = on; S.simpleScore = false;
  try { localStorage.setItem("full", on ? "1" : "0"); } catch { /* private mode */ }
  $("#panel").innerHTML = ""; $("#simple").innerHTML = "";
  render();
  if (S.view === "run") renderReview();
  window.dispatchEvent(new Event("resize"));
}

/* ---------- wiring ---------- */
document.addEventListener("click", e => {
  const t = e.target;
  if (!t.isConnected) return;  // the screen was redrawn by this same click
  if (chatClick(t)) return;
  const other = t.closest("[data-open-run]");
  if (other) { selectRun(other.dataset.openRun); return; }
  if (flowClick(t)) return;
  if (t.closest("[data-full]")) { setFull(!S.full); return; }
  if (t.closest("[data-playbooks]")) { openPlaybooks(S.runKey); return; }
  const ag = t.closest("[data-agent]");
  if (ag) { const id = ag.dataset.agent; if (S.filter === id) { S.filter = null; S.drawer = null; } else { S.filter = id; S.drawer = id; } renderTeam(); renderLog(); renderDrawer(); return; }
  if (t.closest("[data-close]")) { S.drawer = null; renderDrawer(); return; }
  if (t.closest("[data-clear]")) { S.filter = null; S.drawer = null; renderTeam(); renderLog(); renderDrawer(); return; }
  const tab = t.closest(".tab");
  if (tab) { S.tab = tab.dataset.tab; renderPanel(); return; }
  const cv = t.closest("[data-curve]");
  if (cv) { S.curveIdx = +cv.dataset.curve; renderPanel(); return; }
  if (t.closest("#thrReset")) { S.thr = null; renderPanel(); return; }
  const rvb = t.closest("[data-rv]");
  if (rvb) { const id = rvb.dataset.rv; S.reviewAns[id] = { action: rvb.dataset.act, reason: (S.reviewAns[id] || {}).reason || "" }; S.reviewErr = null; renderReview(); return; }
  if (t.closest("#rvSubmit")) { submitReview(); return; }
});
document.addEventListener("input", e => {
  if (e.target.dataset && e.target.dataset.reason) { const id = e.target.dataset.reason; S.reviewAns[id] = { ...(S.reviewAns[id] || { action: "override" }), reason: e.target.value }; return; }
  if (e.target.id === "thrRange" && S.results && S.results.models.threshold) {
    S.thr = +e.target.value;
    const th = S.results.models.threshold;
    Plotly.relayout("c_thr", { "shapes[0]": thrShape(th, S.thr) });
    thrReadout(th);
  }
});
const tip = $("#tooltip");
function showTip(el) { tip.textContent = el.dataset.t; tip.classList.remove("hidden"); const r = el.getBoundingClientRect(); const w = tip.offsetWidth, h = tip.offsetHeight; tip.style.left = Math.max(8, Math.min(innerWidth - w - 8, r.left + r.width / 2 - w / 2)) + "px"; tip.style.top = (r.bottom + h + 14 > innerHeight ? r.top - h - 8 : r.bottom + 8) + "px"; }
document.addEventListener("mouseover", e => { const i = e.target.closest(".ibtn"); if (i) showTip(i); });
document.addEventListener("mouseout", e => { if (e.target.closest(".ibtn")) tip.classList.add("hidden"); });
document.addEventListener("focusin", e => { const i = e.target.closest(".ibtn"); if (i) showTip(i); });
document.addEventListener("focusout", () => tip.classList.add("hidden"));

$("#plainToggle").onchange = e => { S.plain = e.target.checked; document.body.classList.toggle("plain", S.plain); try { localStorage.setItem("plain", S.plain ? "1" : "0"); } catch { /* ignore */ } render(); };
$("#homeBtn").onclick = goHome; $("#newBtn").onclick = goHome; $("#evalBtn").onclick = openEval; $("#playbooksBtn").onclick = () => openPlaybooks(S.runKey || S.pbRun);
$("#fileInput").onchange = e => { onUpload(e.target.files[0]); e.target.value = ""; };
function setLog(open) {
  $("#logWrap").classList.toggle("collapsed", !open);
  document.body.classList.toggle("log-open", open);
  $("#logToggle").textContent = open ? "Collapse" : "Expand";
  $("#logHead").setAttribute("aria-expanded", String(open));
  if (open) { const b = $("#logBody"); b.scrollTop = b.scrollHeight; }
}
$("#logHead").onclick = e => { if (e.target.closest("[data-clear]")) return; setLog($("#logWrap").classList.contains("collapsed")); };
$("#logHead").onkeydown = e => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); setLog($("#logWrap").classList.contains("collapsed")); } };
$("#pastBtn").onclick = e => { e.stopPropagation(); togglePast(); };
$("#pastMenu").addEventListener("click", e => {
  e.stopPropagation();
  const it = e.target.closest("[data-run]");
  if (!it) return;
  togglePast(false);
  const v = it.dataset.run;
  if (v === "__new") goHome(); else selectRun(v);
});
$("#pastMenu").addEventListener("input", e => { if (e.target.id === "pastSearch") { S.pastQ = e.target.value; renderPast(); } });
document.addEventListener("click", e => { if (!e.target.closest(".past")) togglePast(false); });
document.addEventListener("keydown", e => { if (e.key === "Escape") togglePast(false); });
window.addEventListener("resize", () => { document.querySelectorAll(".chart").forEach(el => { try { Plotly.Plots.resize(el); } catch { /* ignore */ } }); });

(async function init() {
  // plain English is ON until someone turns it off; the simple view is the default
  try { S.plain = localStorage.getItem("plain") !== "0"; S.full = localStorage.getItem("full") === "1"; } catch { S.plain = true; }
  // deep link: #run=<api id>&full=1&tab=models&plain=1&agent=guard&view=eval&log=1
  const hp = new URLSearchParams(location.hash.slice(1));
  if (hp.get("tab")) S.tab = hp.get("tab");
  if (hp.get("full")) S.full = hp.get("full") === "1";
  if (hp.get("agent")) S.full = true;
  if (hp.get("plain")) S.plain = hp.get("plain") === "1";
  $("#plainToggle").checked = S.plain; document.body.classList.toggle("plain", S.plain);
  initDrop(); initChat();
  setLog(hp.get("log") === "1");  // the event log starts collapsed to a one-line bar
  render();  // the welcome screen: no run is ever opened unless the address names one
  try { [S.datasets, S.profiles] = await Promise.all([api("/api/datasets"), api("/api/profiles")]); } catch (e) { notice("Could not reach the API: " + e.message); }
  await loadRuns();
  if (hp.get("chat") === "1") setChat(true);
  if (hp.get("run")) { selectRun(hp.get("run")); if (hp.get("agent")) { S.filter = S.drawer = hp.get("agent"); } }
  else if (hp.get("view") === "eval" || hp.get("tab") === "eval") openEval();
  else if (hp.get("view") === "playbooks") openPlaybooks(hp.get("for"));
  else if (hp.get("sample")) pickBenchmark(hp.get("sample"));
  else if (S.view === "welcome") { if (hp.get("samples") === "1") S.samplesOpen = true; render(); syncChat(true); }  // do not close a picker already opened
})();
