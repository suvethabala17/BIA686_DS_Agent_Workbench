/* Clustering results (Phase 9): segment cards, the choice of k, the 2D scatter and the profiles, in the simple
   and full views. Presentation only: every number is copied from the clustering tools' outputs. */
"use strict";

const SEG_COLORS = ["#6ea8ff", "#f5b544", "#3ecf8e", "#e58ac0", "#7fd0ff", "#ff8a6b", "#f0e442", "#e7ebf7"];  // as in the scatter
const isClustering = r => !!(r && r.run.task_type === "clustering");
const segColor = n => SEG_COLORS[(n - 1) % SEG_COLORS.length];

function plotCluster(id, fig, legend = true) {
  if (!fig) return;
  const f = retheme(fig);
  f.layout.showlegend = legend;
  f.layout.legend = { orientation: "h", x: 0, y: -0.2, yanchor: "top", font: { size: 11, color: "#b4bcd6" } };
  f.layout.margin = { l: 48, r: 14, t: 24, b: legend ? 74 : 40 };
  plot(id, f.data, f.layout);
}
function plotHeatmap(id, fig) {
  if (!fig) return;
  const f = retheme(fig);
  for (const tr of f.data) { tr.colorscale = [[0, "#2f6fd0"], [0.5, "#161d33"], [1, "#c8553d"]]; tr.zmid = 0; }
  f.layout.margin = { l: 170, r: 10, t: 10, b: 36 };
  f.layout.plot_bgcolor = "rgba(0,0,0,0)";
  const el = document.getElementById(id);
  if (el) el.style.height = Math.max(280, 28 * (f.data[0].y || []).length + 70) + "px";
  plot(id, f.data, f.layout);
}

function segCards(cl, full) {
  return `<div class="segments">${cl.segments.map(s => `<div class="card segment" style="--seg:${segColor(s.cluster)}">
    <div class="seg-head"><span class="seg-n">${int(s.cluster)}</span><h5>${esc(s.name)}</h5></div>
    <div class="seg-size"><b class="num">${pct(s.share, 1)}</b> of rows · <span class="num">${int(s.size)}</span></div>
    <p>${esc(s.description)}</p>
    ${full ? `<table class="t seg-t"><tr><th>Stands out on</th><th class="r">Segment</th><th class="r">All rows</th></tr>${s.distinguishing.map(d => `<tr><td>${esc(d.text)}</td><td class="r num">${d.kind === "category" ? pct(d.cluster_value) : fmt(d.cluster_value, 2)}</td><td class="r num">${d.kind === "category" ? pct(d.overall_value) : fmt(d.overall_value, 2)}</td></tr>`).join("")}</table>` : ""}
  </div>`).join("")}</div>`;
}
const noStructure = cl => `<div class="callout warn span2"><div class="c-ico">∅</div><div><h4>No meaningful segments in this data</h4><p>${esc(cl.reason || "")}</p><p class="mini">That is a result, not a failure: splitting these rows into groups would invent differences that are not there.</p></div></div>`;
const kChart = (cl, cls = "span2") => gcard("How the number of segments was chosen", "For each number of segments: how well separated they are (compared with data that has no structure at all), and how stable they are when the data is resampled. The star marks the recommendation of a fixed rule.", cl.k_figure ? '<div id="c_k" class="chart kchart"></div>' : waiting("Appears after the clustering step."), { cls, plain: "Why this many groups?", sub: cl.reason ? esc(cl.reason) : "", noCap: true });
const scatterCard = (cl, cls = "") => gcard("Rows in two dimensions", "Each dot is a row, placed by a two-dimensional summary of all the columns used. Colours are the segments. Overlap here can look worse than it is.", cl.scatter_figure ? '<div id="c_scatter" class="chart tall"></div>' : waiting("No scatter for this run."), { cls, plain: "A map of your rows", noCap: true });
const heatCard = (cl, cls = "") => gcard("What sets each segment apart", "Red: higher or more common than average. Blue: lower or rarer. The text in each cell is the segment's own value.", cl.heatmap_figure ? '<div id="c_heat" class="chart tall"></div>' : waiting("No segment profiles for this run."), { cls, plain: "Segment profiles", noCap: true });
function drawCluster(cl) {
  if (cl.k_figure) plotCluster("c_k", cl.k_figure);
  if (cl.scatter_figure) plotCluster("c_scatter", cl.scatter_figure);
  if (cl.heatmap_figure) plotHeatmap("c_heat", cl.heatmap_figure);
}

function clusterSimple(r, el, tail) {
  const cl = r.clustering;
  const kd = r.key_decisions || [];
  el.innerHTML = `
    <div class="card gcard summary"><h4>Summary</h4><p>${esc(r.executive_summary || r.run.stop_reason || (cl.verdict ? `${cl.verdict}. ${cl.reason || ""}` : "No summary was written for this run."))}</p>${r.limitations ? `<div class="mini limits"><b>Keep in mind:</b> ${esc(r.limitations)}</div>` : ""}</div>
    ${cl.meaningful === false ? noStructure(cl) : cl.segments.length ? segCards(cl, false) : ""}
    <div class="grid2">
      ${kChart(cl)}
      ${cl.meaningful ? scatterCard(cl) : ""}
      <div class="card gcard ${cl.meaningful ? "" : "span2"}"><h4>Key decisions: what was left out, and why</h4>${kd.length ? `<ul class="decisions">${kd.map(d => `<li><span class="col-tag">${esc(d.column)}</span><p>${esc(d.reason)}</p></li>`).join("")}</ul>` : '<div class="mini">No column was left out.</div>'}</div>
    </div>${tail}`;
  drawCluster({ ...cl, heatmap_figure: null });
}

function clusterTab(r, p) {
  const cl = r.clustering, cr = r.diagnostics.critic;
  const cls = { signed_off: "good", reopened: "warn", blocked: "bad", pending: "warn" }[cr.verdict];
  const pts = [...cr.notes.map(n => `<li><b>${esc(n.title)}.</b> ${esc(n.detail)}</li>`), ...cr.failed_checks.map(n => `<li>${n.critical ? "<b>Critical check failed:</b> " : "Note: "}${esc(n.title)}. ${esc(n.detail)}</li>`)];
  p.innerHTML = `<div class="grid2">
    ${!cl.done ? waiting("Segments appear after the clustering step.") : cl.meaningful ? `<div class="span2">${segCards(cl, true)}</div>` : noStructure(cl)}
    ${kChart(cl)}
    ${cl.meaningful ? scatterCard(cl) + heatCard(cl) : ""}
    <div class="callout ${cls} span2"><div class="c-ico">${cr.verdict === "signed_off" ? "✔" : "⏳"}</div><div><h4>Critic recommendation · ${esc(cr.headline)}</h4>${pts.length ? `<ul>${pts.slice(0, 3).join("")}</ul>` : ""}</div></div>
  </div>`;
  drawCluster(cl);
}

function clusterKTab(r, p) {
  const cl = r.clustering;
  const rows = cl.k_rows || [];
  const table = rows.length ? `<div class="tscroll"><table class="t"><tr><th>Segments (k)</th><th class="r">Silhouette</th><th class="r">No-structure reference</th><th class="r">Stability</th><th class="r">Davies-Bouldin</th><th class="r">Calinski-Harabasz</th><th class="r">Inertia</th><th class="r">Smallest share</th><th class="r">GMM BIC</th></tr>${rows.map(x => `<tr class="${x.k === cl.k ? "sel" : ""}"><td class="num">${int(x.k)}${x.k === cl.k ? " ★" : ""}</td><td class="r num">${fmt(x.silhouette)}</td><td class="r num">${fmt(x.null_silhouette)}</td><td class="r num">${fmt(x.stability, 2)}</td><td class="r num">${fmt(x.davies_bouldin, 2)}</td><td class="r num">${int(x.calinski_harabasz)}</td><td class="r num">${int(x.inertia)}</td><td class="r num">${pct(x.min_share, 1)}</td><td class="r num">${int(x.gmm_bic)}</td></tr>`).join("")}</table></div>` : waiting("Appears after the clustering step.");
  p.innerHTML = `<div class="grid2">
    ${gcard("Every number of segments that was tried", "k-means scores for each number of segments, plus the BIC of a Gaussian mixture (lower is better). The starred row is the rule's choice.", table, { cls: "span2", plain: "The scores behind the choice", sub: esc(cl.reason || "") })}
    ${gcard("Columns used", "Numbers are scaled so no column dominates because of its units; categories are encoded. IDs and constant columns are left out by policy.", `<div class="k-lines" style="gap:8px"><div>${(cl.columns_used || []).map(c => `<span class="col-tag">${esc(c)}</span>`).join(" ")}</div><div class="mini">${esc(cl.preprocess_summary || "")}</div></div>`, { cls: "span2", plain: "What the grouping looks at" })}
    ${cl.hdbscan_summary ? gcard("Second opinion: HDBSCAN", "A density-based method that finds its own number of groups and may call rows noise. Shown for comparison; it does not decide.", `<p class="mini">${esc(cl.hdbscan_summary)}</p>`, { cls: "span2", plain: "Another method's view" }) : ""}
  </div>`;
}

function clusterKpis(r, el) {
  const cl = r.clustering, cr = r.kpis.critic;
  const line = (lab, v) => `<div>${lab} <span class="num">${v}</span></div>`;
  el.innerHTML =
    kpiCard("Segments", "Groups found", "The number of segments chosen by a fixed rule: the smallest number close to the best separation that is also stable.", !cl.done ? DASH : cl.meaningful ? `${int(cl.k)}<small>${esc(cl.algorithm_name || "")}</small>` : "None<small>no structure</small>", line("Rows used", int(cl.n_rows)) + line("Columns used", int((cl.columns_used || []).length)), cl.done ? chip(cl.meaningful ? "meaningful" : "no meaningful clusters", cl.meaningful ? "good" : "warn") : "") +
    kpiCard("Separation", "How distinct they are", "Silhouette: higher means rows sit closer to their own segment than to others. The reference is the same measure on data with no structure.", !cl.done ? DASH : `${fmt(cl.silhouette, 2)}<small>silhouette</small>`, line("No-structure reference", fmt(cl.null_silhouette, 2)), "") +
    kpiCard("Stability", "Same groups again?", "Agreement between the segments and those found on resampled copies of the data (adjusted Rand index; 1 means identical).", !cl.done ? DASH : `${fmt(cl.stability != null ? cl.stability : cl.best_stability_any, 2)}<small>${cl.stability != null ? "of the choice" : "best seen"}</small>`, line("Held-out test", "none (no target)"), "") +
    kpiCard("Critic", "The reviewer", r.tips.kpi_critic, cr.total == null ? DASH : `${int(cr.passed)}<small>/ ${int(cr.total)} checks passed</small>`, line("Sign-off", cr.total == null ? DASH : cr.signoff ? "yes" : "no"), cr.total == null ? "" : chip(cr.signoff ? "signed off" : "not signed off", cr.signoff ? "good" : "bad"));
}

/* the scoring tab for a clustering model: new rows are assigned to the nearest segment */
function clusterScoreCard(c) {
  return `<div class="k-lines" style="gap:5px"><div>Assigns each new row to one of <b>${int(c.n_segments)}</b> segments</div>
    <div>${(c.segment_names || []).map((n, i) => `<span class="chip mute" style="border-left:3px solid ${segColor(i + 1)}">${int(i + 1)} · ${esc(n)}</span>`).join(" ")}</div>
    <div class="mini">Trained ${esc(localWhen(c.created_at))} on ${int(c.n_train)} rows</div></div>`;
}
function clusterScored(c, d) {
  const inCols = c.features.slice(0, 5).map(f => f.name);
  const prob = d.rows.some(x => x.probability != null);
  const rows = d.rows.map((row, i) => `<tr><td class="r mini">${row.row + 1}</td><td><span class="seg-dot" style="background:${segColor(row.segment)}"></span><b>${esc(row.prediction)}</b></td><td class="r num">${prob ? pct(row.probability, 1) : fmt(row.distance, 2)}</td>${inCols.map(n => `<td class="mono mini">${D((d.input_preview[i] || {})[n])}</td>`).join("")}</tr>`).join("");
  return `<div class="tscroll"><table class="t"><tr><th class="r">#</th><th>Segment</th><th class="r">${prob ? "Membership" : "Distance to centre"}</th>${inCols.map(n => `<th>${esc(n)}</th>`).join("")}</tr>${rows}</table></div>`;
}
