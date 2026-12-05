/* The chat panel (Phase 9). Presentation only: replies arrive already grounded, as text pieces and reference
   chips whose values the server resolved from tool outputs. Loaded before app.js; uses its globals when called. */
"use strict";

const C = {
  open: false, view: null, key: null, session: null, profile: null, busy: false, pending: null, error: "",
  file: null, benchmark: "", uploadId: null, source: "", review: false, draft: "", chip: null, seq: 0,
};

/* which conversation is on screen: the run being viewed, or the not-yet-started one */
const chatRun = () => (S.view === "run" ? S.runKey : null);
const chatDefaultProfile = () => { const ai = aiReady(); return ai ? ai.name : "autopilot"; };
function chatSource() {
  if (S.view === "setup" && S.flow) return { ...S.flow.source, label: S.flow.info.filename.replace(/^[0-9a-f]{8}_/, "") };
  if (C.file) return { file: C.file, label: C.file.name };
  if (C.uploadId) return { upload_id: C.uploadId, label: C.source };
  if (C.benchmark) return { benchmark: C.benchmark, label: C.benchmark };
  return null;
}

function setChat(open) {
  C.open = open;
  document.body.classList.toggle("chat-open", open);
  $("#chat").classList.toggle("hidden", !open);
  $("#chatBtn").classList.toggle("accent", open);
  $("#chatBtn").setAttribute("aria-expanded", String(open));
  if (open) syncChat(true);
  window.dispatchEvent(new Event("resize"));
}

/* (re)load the conversation when the screen changes to another run */
async function syncChat(force) {
  if (!C.open) return;
  const run = chatRun();
  const key = run || `pre:${C.session || ""}`;
  if (!force && key === C.key) return;
  if (key !== C.key) { C.chip = null; C.error = ""; }
  C.key = key;
  const seq = ++C.seq;
  const q = new URLSearchParams();
  if (run) q.set("run_id", run); else { if (C.session) q.set("session", C.session); q.set("profile", C.profile || chatDefaultProfile()); }
  try {
    const v = await api(`/api/chat?${q}`);
    if (seq !== C.seq) return;
    C.view = v;
  } catch (e) {
    if (seq !== C.seq) return;
    C.view = { enabled: false, reason: e.message, messages: [] };
  }
  renderChat();
}

const CLOSING = /^[)\].,;:%!?]+/;
function chatParts(m, i) {
  if (m.role === "user" || !m.parts || !m.parts.length) return esc(m.text);
  const texts = m.parts.map(p => (p.type === "text" ? p.text : ""));
  return m.parts.map((p, j) => {
    if (p.type === "text") return esc(texts[j]);
    const chip = `<button class="refchip ${C.chip === `${i}.${j}` ? "on" : ""}" data-ref="${i}.${j}" title="From ${esc(p.tool)}. Click to see the evidence.">${esc(p.value)}</button>`;
    const tail = ((m.parts[j + 1] || {}).type === "text" && texts[j + 1].match(CLOSING)) || null;
    if (!tail) return chip;
    texts[j + 1] = texts[j + 1].slice(tail[0].length);  // keep closing punctuation on the chip's line
    return `<span class="nowrap">${chip}${esc(tail[0])}</span>`;
  }).join("");
}
function evidenceCard(m, i) {
  if (!C.chip || +C.chip.split(".")[0] !== i) return "";
  const p = (m.parts || [])[+C.chip.split(".")[1]];
  if (!p) return "";
  return `<div class="evidence"><div class="ev-head"><b>Evidence</b><button class="x" data-ref-close title="Close">×</button></div>
    <dl><dt>Value shown</dt><dd class="mono">${esc(p.value)}</dd><dt>Computed by</dt><dd class="mono">${esc(p.tool)}</dd>
    <dt>Saved output</dt><dd class="mono">${esc(p.output_id)} · ${esc(p.field)}</dd>${p.summary ? `<dt>Tool summary</dt><dd>${esc(p.summary)}</dd>` : ""}</dl></div>`;
}
function chatMessage(m, i) {
  const actions = (m.actions || []).map(a => {
    const id = a.api_id || a.run_id;
    if (id === S.runKey && S.view === "run") return "";
    return `<button class="btn small" data-open-run="${esc(id)}">${a.type === "what_if_started" ? "Open the what-if run →" : "Open the run →"}</button>`;
  }).join("");
  const kind = { question: "asking", plan: "plan", cannot: "not available", error: "no answer" }[m.kind];
  return `<div class="msg ${m.role} k-${esc(m.kind)}">${m.role === "assistant" && kind ? `<span class="msg-kind">${kind}</span>` : ""}<div class="bubble">${chatParts(m, i)}</div>${evidenceCard(m, i)}${actions ? `<div class="msg-actions">${actions}</div>` : ""}</div>`;
}

function renderChat() {
  const el = $("#chat");
  if (!C.open) return;
  const v = C.view || { enabled: true, messages: [] };
  const run = chatRun();
  const src = run ? null : chatSource();
  const msgs = v.messages || [];
  const examples = run
    ? (S.results && S.results.run.task_type === "clustering"
      ? ["Describe the segments", "How sure are you about this number of segments?"]
      : ["Why was a column left out?", "What drives the predictions?", "What happens without the strongest column?"])
    : ["Here's my data, predict which customers will cancel", "Group my customers into segments"];
  const intro = msgs.length || C.pending || !v.enabled ? "" : `<div class="chat-intro"><p>${run ? "Ask about this run. Every number in an answer comes from a tool output; click it to see where." : "Say what you want to find out. I ask before assuming, then start the run."}</p>${v.enabled ? examples.map(x => `<button class="example" data-say="${esc(x)}">${esc(x)}</button>`).join("") : ""}</div>`;
  const pre = run ? "" : `<div class="chat-src">
      ${src ? `<span class="col-tag" title="Data for this conversation">${esc(src.label)}</span>` : '<span class="mini">No data attached.</span>'}
      ${S.view === "setup" ? "" : `<button class="linkbtn" data-chat-file>attach a file</button>
      <select class="select small" id="chatSample" aria-label="Sample dataset"><option value="">or a sample…</option>${S.datasets.map(d => `<option value="${esc(d.name)}" ${d.name === C.benchmark ? "selected" : ""}>${esc(d.name)}</option>`).join("")}</select>`}
      <select class="select small" id="chatProfile" aria-label="AI model">${S.profiles.map(p => `<option value="${esc(p.name)}" ${p.name === (C.profile || chatDefaultProfile()) ? "selected" : ""} ${p.key_set ? "" : "disabled"}>${esc(p.name)}</option>`).join("")}</select>
    </div>`;
  const body = $("#chatBody");
  const atEnd = !body || body.scrollTop + body.clientHeight >= body.scrollHeight - 30;
  const keepScroll = body ? body.scrollTop : 0;
  const input = $("#chatInput");
  const focused = input && document.activeElement === input;
  if (input) C.draft = input.value;
  el.innerHTML = `<div class="chat-head"><h3>Chat</h3><span class="mini">${run ? "about this run" : "start an analysis"}</span><span class="spacer"></span><button class="x" data-chat-close title="Close chat">×</button></div>
    ${pre}
    <div class="chat-body" id="chatBody">${intro}${msgs.map(chatMessage).join("")}${C.pending ? `<div class="msg user"><div class="bubble">${esc(C.pending)}</div></div><div class="msg assistant"><div class="bubble thinking">Working on it…</div></div>` : ""}${C.error ? `<div class="notice err">${esc(C.error)}</div>` : ""}</div>
    ${v.enabled ? `<form class="chat-form" id="chatForm">${run ? "" : `<label class="chk"><input type="checkbox" id="chatReview" ${C.review ? "checked" : ""}> Let me check excluded columns before training</label>`}
      <div class="chat-row"><textarea id="chatInput" rows="2" maxlength="1000" placeholder="${run ? "Ask about the results…" : "e.g. predict which customers will cancel"}" ${C.busy ? "disabled" : ""}></textarea><button class="btn primary" type="submit" ${C.busy ? "disabled" : ""}>Send</button></div></form>`
      : `<div class="chat-off">${esc(v.reason || "Chat is not available.")}</div>`}`;
  const ni = $("#chatInput");
  if (ni) { ni.value = C.draft; if (focused) ni.focus(); }
  const nb = $("#chatBody");
  nb.scrollTop = atEnd ? nb.scrollHeight : keepScroll;
}

async function sendChat(text) {
  const message = (text || "").trim();
  if (!message || C.busy) return;
  const run = chatRun();
  const fd = new FormData();
  fd.set("message", message);
  if (run) fd.set("run_id", run);
  else {
    fd.set("profile", C.profile || chatDefaultProfile());
    fd.set("review_decisions", C.review ? "true" : "false");
    if (C.session) fd.set("session", C.session);
    const src = chatSource();
    const sig = src ? src.label : "";
    if (src && sig !== C.sent) {  // the data goes up once per conversation
      if (src.file) fd.set("file", src.file); else if (src.benchmark) fd.set("benchmark", src.benchmark); else fd.set("upload_id", src.upload_id);
    }
  }
  C.busy = true; C.pending = message; C.draft = ""; C.error = ""; C.chip = null;
  if ($("#chatInput")) $("#chatInput").value = "";
  renderChat();
  const key = C.key;
  try {
    const r = await api("/api/chat", { method: "POST", body: fd });
    C.busy = false; C.pending = null;
    if (!run) {
      C.session = r.session; C.sent = (chatSource() || {}).label || "";
      if (r.upload_id) { C.uploadId = r.upload_id; C.source = C.file ? C.file.name : C.source; C.sent = C.source; C.file = null; }
    }
    if (r.started_run) {  // follow the new run; its folder now holds the conversation
      resetChatDraft();
      S.flow = null; selectRun(r.started_run); loadRuns();
      return;
    }
    if (key !== C.key) return;
    C.key = null; await syncChat(true);
    if (r.message.actions && r.message.actions.length) loadRuns();
  } catch (e) {
    C.busy = false; C.pending = null; C.draft = message;
    C.error = e.message; renderChat();
  }
}
function resetChatDraft() { Object.assign(C, { session: null, file: null, uploadId: null, benchmark: "", source: "", sent: "", key: null, chip: null, error: "" }); }

function chatClick(t) {
  if (t.closest("#chatBtn")) { setChat(!C.open); return true; }
  if (t.closest("[data-chat-close]")) { setChat(false); return true; }
  if (!t.closest("#chat")) return false;
  const chipEl = t.closest("[data-ref]");
  if (chipEl) { C.chip = C.chip === chipEl.dataset.ref ? null : chipEl.dataset.ref; renderChat(); const card = $("#chat .evidence"); if (card) card.scrollIntoView({ block: "nearest" }); return true; }
  if (t.closest("[data-ref-close]")) { C.chip = null; renderChat(); return true; }
  const say = t.closest("[data-say]");
  if (say) { const i = $("#chatInput"); if (i) { i.value = say.dataset.say; C.draft = i.value; i.focus(); } return true; }
  const open = t.closest("[data-open-run]");
  if (open) { S.flow = null; selectRun(open.dataset.openRun); return true; }
  if (t.closest("[data-chat-file]")) { $("#chatFile").click(); return true; }
  return false;
}

function initChat() {
  $("#chat").addEventListener("submit", e => { e.preventDefault(); sendChat($("#chatInput").value); });
  $("#chat").addEventListener("keydown", e => { if (e.key === "Enter" && !e.shiftKey && e.target.id === "chatInput") { e.preventDefault(); sendChat(e.target.value); } });
  $("#chat").addEventListener("change", e => {
    if (e.target.id === "chatSample") { resetChatDraft(); C.benchmark = e.target.value; syncChat(true); }
    if (e.target.id === "chatProfile") { C.profile = e.target.value; C.session = null; C.sent = ""; C.key = null; syncChat(true); }
    if (e.target.id === "chatReview") C.review = e.target.checked;
  });
  $("#chatFile").onchange = e => { const f = e.target.files[0]; e.target.value = ""; if (!f) return; resetChatDraft(); C.file = f; syncChat(true); };
}
