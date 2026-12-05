/* Playbooks page and the "what went wrong" strip of a run. Presentation only. */
"use strict";
const HANDLED_WORDS = { retry: "Retried", fallback: "Fallback", skip: "Skipped", stop: "Run stopped", profile_switch: "Switched AI provider" };
const STEP_WORDS = { plan: "planning", profile: "data profile", quality: "data checks", review: "decision review", features: "features", cluster: "clustering", modeling: "model comparison", tuning: "tuning", explain: "explanation", critique: "critic review", final_evaluation: "final evaluation", report: "report" };

/* a timeline of everything the orchestrator had to handle, with the reason; empty when nothing went wrong */
function renderHandled() {
  const el = $("#handled"), st = S.status;
  const list = (S.view === "run" && st && st.recoveries) || [];
  if (!list.length) { el.innerHTML = ""; return; }
  const rows = list.map(x => `<li><span class="h-ico" aria-hidden="true">!</span><div><b>${esc(HANDLED_WORDS[x.kind] || x.kind)}${x.ok ? "" : " (did not work)"}</b> <span class="mini">${esc(timeOf(x.at))} · ${esc(STEP_WORDS[x.step] || x.step)} · ${esc(x.agent)}</span><div>${esc(x.action)}</div><div class="mini h-why">Why: ${esc(x.reason)}</div></div></li>`).join("");
  const open = el.querySelector("details") ? el.querySelector("details").open : list.some(x => x.kind !== "retry");
  el.innerHTML = `<details class="card handled" ${open ? "open" : ""}><summary><span class="h-ico" aria-hidden="true">!</span> What went wrong and how it was handled <span class="chip warn">${list.length}</span></summary><ul>${rows}</ul></details>`;
}

function openPlaybooks(runKey) {
  const key = runKey || null;
  leaveRun("playbooks");
  S.pbRun = key; S.pb = null;
  notice(""); render();
}

async function renderPlaybooks() {
  const p = $("#panel");
  if (!S.pb) {
    p.innerHTML = waiting("Loading playbooks…");
    const key = S.pbRun;
    try { S.pb = await api(`/api/playbooks${key ? `?run_id=${encodeURIComponent(key)}` : ""}`); } catch (e) { p.innerHTML = waiting(e.message); return; }
  }
  if (S.view !== "playbooks") return;
  const d = S.pb, run = d.run;
  const loaded = run ? run.loaded : [];
  const fired = new Set(loaded.map(x => x.name));
  const md = text => `<div class="prose">${window.marked ? marked.parse(esc(text).replace(/&quot;/g, '"').replace(/&#39;/g, "'")) : esc(text)}</div>`;
  const why = x => `${esc(x.reasons.join("; "))}${x.evidence.length ? `<div class="mini mono">${esc(x.evidence.map(e => `${e.output_id}.${e.field}`).join(", "))}</div>` : ""}`;
  const table = !run ? "" : `<div class="card gcard"><h4>Playbooks used by this run</h4><div class="g-sub">“${esc(run.goal)}” · ${esc(run.dataset)} <button class="btn small ghost" data-open-run="${esc(run.run_key)}">Back to the run</button></div>
    ${loaded.length ? `<div class="tscroll"><table class="t"><tr><th>Playbook</th><th>Agent</th><th>Step</th><th>Why it was loaded</th><th></th></tr>${loaded.map(x => `<tr><td class="mono">${esc(x.name)}</td><td>${esc(x.agent)}</td><td class="mono mini">${esc(x.step)}</td><td>${why(x)}</td><td>${x.via === "agent_read" ? chip("read by the agent", "info") : x.injected ? chip("given to the agent", "good") : chip(x.note || "not given", "warn")}</td></tr>`).join("")}</table></div>` : '<div class="mini">No situational playbook matched this run.</div>'}</div>`;
  const cards = d.playbooks.map(b => `<details class="card pbook" ${fired.has(b.name) ? "open" : ""}><summary><b class="mono">${esc(b.name)}</b> ${run ? (fired.has(b.name) ? chip("fired", "good") : chip("did not fire", "mute")) : ""}<div class="mini">${esc(b.description)}</div></summary>
    <div class="mini">Applies to ${esc(b.applies_to.join(", "))} · priority ${int(b.priority)}</div><div class="mini">Trigger (checked by code): <code>${esc(b.trigger)}</code></div>${md(b.body)}</details>`).join("");
  const agents = d.agents.map(a => `<details class="card pbook"><summary><b class="mono">${esc(a.name)}</b><div class="mini">System prompt</div></summary>${md(a.body)}</details>`).join("");
  p.innerHTML = `${table}<h3 class="pb-h">Situational playbooks <span class="mini">loaded only when their trigger is true</span></h3>${cards}<h3 class="pb-h">Agent playbooks <span class="mini">each agent's standing instructions</span></h3>${agents}`;
}
