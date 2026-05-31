// =============================================================================
// Demand Compass — agentic dashboard frontend (no build step, vanilla ES module)
//
// Talks to the same-origin FastAPI backend over relative /api/... paths:
//   GET  /api/health           -> { status, decompose_provider, demand_source }
//   GET  /api/catalog          -> markets + driver categories
//   POST /api/decompose {idea} -> { idea_id, primitives:[...] }
//   GET  /api/report/demo      -> a real prior report_json (verbatim)
//   POST /api/run {idea}       -> { report_json } (best-effort on Lambda)
//   GET  /api/run/stream?idea= -> SSE: {event:<stage>, data:{...}} ... "done"
//
// Streaming is tolerant of BOTH incremental delivery (local uvicorn, true SSE)
// AND buffered all-at-once delivery (Lambda + Mangum): each stage event is
// handled idempotently, so a burst of events renders the same final state as a
// slow trickle.
// =============================================================================

// ----- the 7 canonical pipeline stages (display order) ----------------------
const STAGES = [
  { key: "decompose", name: "Decompose", tag: "idea → primitives" },
  { key: "resolve", name: "Resolve markets", tag: "primitives → markets" },
  { key: "series_build", name: "Build series", tag: "trends → demand series" },
  { key: "forecast", name: "Forecast", tag: "Sybilion p10/p50/p90" },
  { key: "supply", name: "Supply estimate", tag: "v1 neutral stub" },
  { key: "score", name: "Asymmetry score", tag: "rank markets" },
  { key: "report", name: "Report", tag: "verdicts + rationale" },
];

// Alternate event keys the backend may emit -> our canonical stage key.
const STAGE_ALIASES = {
  decomposition: "decompose",
  markets: "resolve",
  resolve_markets: "resolve",
  series: "series_build",
  series_built: "series_build",
  forecasts: "forecast",
  supply_estimate: "supply",
  asymmetry_score: "score",
  scoring: "score",
  ranking: "score",
  final: "report",
  report_json: "report",
};

const STAGE_INDEX = Object.fromEntries(STAGES.map((s, i) => [s.key, i]));

// ----- DOM handles -----------------------------------------------------------
const $ = (id) => document.getElementById(id);
const el = {
  ideaInput: $("idea-input"),
  btnRun: $("btn-run"),
  btnDecompose: $("btn-decompose"),
  btnDemo: $("btn-demo"),
  statusPill: $("status-pill"),
  timeline: $("timeline"),
  results: $("results"),
  resultsEmpty: $("results-empty"),
  resultsSub: $("results-sub"),
  providerLine: $("provider-line"),
  topbarMeta: $("topbar-meta"),
};

// ----- run-scoped state ------------------------------------------------------
let activeSource = null; // current EventSource, if any
let runToken = 0; // bumps every run to ignore stale async results
const charts = []; // live uPlot instances (destroyed between runs)

// =============================================================================
// Boot
// =============================================================================
init();

function init() {
  renderTimeline();
  wireControls();
  loadHealth();
  // Default view: instantly show real data so the dashboard is never blank.
  replayDemo({ silent: true });
}

function wireControls() {
  el.btnRun.addEventListener("click", () => runLive());
  el.btnDecompose.addEventListener("click", () => decompose());
  el.btnDemo.addEventListener("click", () => replayDemo());
  el.ideaInput.addEventListener("keydown", (e) => {
    if (e.key === "Enter") runLive();
  });
}

async function loadHealth() {
  try {
    const r = await fetch("/api/health");
    if (!r.ok) return;
    const h = await r.json();
    const provider = h.decompose_provider || "—";
    const source = h.demand_source || "—";
    el.providerLine.textContent = `decompose: ${provider} · demand: ${source}`;
    el.topbarMeta.innerHTML =
      chip("decompose", provider) + chip("demand", source);
  } catch {
    // health is advisory; the dashboard still works offline against the demo.
  }
}

function chip(label, value) {
  return `<span class="meta-chip">${esc(label)} <b>${esc(value)}</b></span>`;
}

// =============================================================================
// Timeline rendering + stage status
// =============================================================================

function renderTimeline() {
  el.timeline.innerHTML = STAGES.map(
    (s) => `
    <li class="stage pending" id="stage-${s.key}">
      <span class="stage-icon">○</span>
      <div class="stage-title">
        <span class="stage-name">${esc(s.name)}</span>
      </div>
      <div class="stage-tag">${esc(s.tag)}</div>
      <div class="stage-detail" id="detail-${s.key}"></div>
    </li>`
  ).join("");
}

function resetTimeline() {
  for (const s of STAGES) {
    setStageStatus(s.key, "pending");
    const d = $(`detail-${s.key}`);
    if (d) d.innerHTML = "";
  }
}

// Status: "pending" | "running" | "done" | "error".
function setStageStatus(key, status) {
  const node = $(`stage-${key}`);
  if (!node) return;
  node.classList.remove("pending", "running", "done", "error");
  node.classList.add(status);
  const icon = node.querySelector(".stage-icon");
  if (icon) {
    icon.textContent =
      status === "done"
        ? "✓"
        : status === "running"
          ? "⠿"
          : status === "error"
            ? "!"
            : "○";
  }
}

// Mark a stage done and (idempotently) advance the next pending one to running.
// This is the crux of buffered-vs-incremental tolerance: each completed event
// marks its own stage done and lights the next, so a burst leaves every passed
// stage green and only the final one running until "done" arrives.
function completeStage(key, runningNext = true) {
  const idx = STAGE_INDEX[key];
  if (idx === undefined) return;
  // Any earlier stage that never got an explicit event is implied done.
  for (let i = 0; i <= idx; i++) setStageStatus(STAGES[i].key, "done");
  if (runningNext && idx + 1 < STAGES.length) {
    setStageStatus(STAGES[idx + 1].key, "running");
  }
}

function allStagesDone() {
  for (const s of STAGES) setStageStatus(s.key, "done");
}

// =============================================================================
// Status pill + button lock
// =============================================================================

function setStatus(text, kind = "idle") {
  el.statusPill.textContent = text;
  el.statusPill.className = `status-pill ${kind}`;
}

function lockButtons(locked) {
  el.btnRun.disabled = locked;
  el.btnDecompose.disabled = locked;
  el.btnDemo.disabled = locked;
}

function ideaText() {
  return (el.ideaInput.value || "").trim();
}

// Begin a fresh run: invalidate stale callbacks, close any open stream,
// clear charts + timeline + results.
function beginRun() {
  runToken += 1;
  if (activeSource) {
    activeSource.close();
    activeSource = null;
  }
  destroyCharts();
  resetTimeline();
  el.results.innerHTML = "";
  el.resultsEmpty.classList.add("hidden");
  return runToken;
}

// =============================================================================
// Action: Run (live) — Server-Sent Events stream of pipeline stages
// =============================================================================

function runLive() {
  const idea = ideaText();
  if (!idea) {
    el.ideaInput.focus();
    return;
  }
  const token = beginRun();
  setStageStatus("decompose", "running");
  setStatus("streaming…", "running");
  lockButtons(true);
  el.resultsSub.textContent = "running pipeline";

  // EventSource handles both incremental and buffered (Lambda) delivery:
  // buffered just means every message fires back-to-back on connection close.
  let source;
  try {
    source = new EventSource(`/api/run/stream?idea=${encodeURIComponent(idea)}`);
  } catch {
    // Browser without EventSource (rare) — fall back to the JSON run endpoint.
    runJsonFallback(idea, token);
    return;
  }
  activeSource = source;

  let sawAnyStage = false;
  let finished = false;

  const finish = (kind, text) => {
    if (finished) return;
    finished = true;
    source.close();
    if (activeSource === source) activeSource = null;
    if (token !== runToken) return;
    lockButtons(false);
    setStatus(text, kind);
  };

  // Generic SSE message (server may send unnamed events or named "done").
  source.onmessage = (ev) => {
    if (token !== runToken) return;
    const payload = safeParse(ev.data);
    if (!payload) return;
    
    // If the generic message is an error envelope.
    if (payload.event === "error" || payload.error) {
      showError(payload.message || payload.error);
      finish("error", "error");
      return;
    }

    sawAnyStage = true;
    handleStageEnvelope(payload);
    if (envelopeIsDone(payload)) {
      allStagesDone();
      finish("done", "complete");
    }
  };

  // Named "done" event (sse-starlette can emit `event: done`).
  source.addEventListener("done", (ev) => {
    if (token !== runToken) return;
    const payload = safeParse(ev.data);
    if (payload) handleStageEnvelope({ event: "report", data: payload });
    allStagesDone();
    finish("done", "complete");
  });

  // Named per-stage events, if the backend uses `event: <stage>`.
  for (const s of STAGES) {
    source.addEventListener(s.key, (ev) => {
      if (token !== runToken) return;
      sawAnyStage = true;
      handleStageEnvelope({ event: s.key, data: safeParse(ev.data) || {} });
    });
  }

  // Handle explicit error events from the pipeline.
  source.addEventListener("error", (ev) => {
    if (token !== runToken) return;
    const data = safeParse(ev.data);
    if (data && data.error) {
      showError(data.message || data.error);
      finish("error", "error");
    }
  });

  source.onerror = () => {
    if (token !== runToken) {
      source.close();
      return;
    }
    // EventSource fires onerror both on transient reconnect and on normal
    // server close. If we already streamed stages and the connection is closed,
    // treat it as a graceful end; otherwise fall back to the JSON run endpoint.
    if (source.readyState === EventSource.CLOSED) {
      if (sawAnyStage) {
        allStagesDone();
        finish("done", "complete");
      } else {
        source.close();
        if (activeSource === source) activeSource = null;
        runJsonFallback(idea, token);
      }
    }
  };
}

// POST /api/run fallback (used when SSE is unavailable or never produced data).
async function runJsonFallback(idea, token) {
  setStatus("running (buffered)…", "running");
  lockButtons(true);
  try {
    const r = await fetch("/api/run", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ idea }),
    });
    if (token !== runToken) return;
    const body = await r.json();
    if (!r.ok) {
      showError(body.detail || body.error || `run failed (${r.status})`);
      finishWith(token, "error", "error");
      return;
    }
    const report = body.report_json || body;
    allStagesDone();
    renderReport(report);
    finishWith(token, "done", "complete");
  } catch (e) {
    if (token !== runToken) return;
    showError(`run failed: ${e}`);
    finishWith(token, "error", "error");
  }
}

function finishWith(token, kind, text) {
  if (token !== runToken) return;
  lockButtons(false);
  setStatus(text, kind);
}

// =============================================================================
// Action: Decompose (live Bedrock) — POST /api/decompose
// =============================================================================

async function decompose() {
  const idea = ideaText();
  if (!idea) {
    el.ideaInput.focus();
    return;
  }
  const token = beginRun();
  setStageStatus("decompose", "running");
  setStatus("decomposing on Bedrock…", "running");
  lockButtons(true);
  el.resultsSub.textContent = "decompose only";
  try {
    const r = await fetch("/api/decompose", {
      method: "POST",
      headers: { "content-type": "application/json" },
      body: JSON.stringify({ idea }),
    });
    if (token !== runToken) return;
    const body = await r.json();
    if (!r.ok) {
      showError(body.detail || body.error || `decompose failed (${r.status})`);
      finishWith(token, "error", "error");
      return;
    }
    handleStageEnvelope({ event: "decompose", data: body });
    setStageStatus("decompose", "done");
    // Decompose is a single-stage action: leave the remaining stages pending.
    el.resultsEmpty.classList.remove("hidden");
    el.resultsEmpty.querySelector("p").textContent =
      "Decomposition ready — see the primitives in the pipeline panel. Run the full pipeline to rank markets.";
    finishWith(token, "done", "decomposed");
  } catch (e) {
    if (token !== runToken) return;
    showError(`decompose failed: ${e}`);
    finishWith(token, "error", "error");
  }
}

// =============================================================================
// Action: Replay demo — GET /api/report/demo, then animate the stages
// =============================================================================

async function replayDemo(opts = {}) {
  const silent = opts.silent === true;
  const token = beginRun();
  if (!silent) {
    setStatus("replaying demo…", "running");
    lockButtons(true);
  }
  let report;
  try {
    const r = await fetch("/api/report/demo");
    if (!r.ok) throw new Error(`demo ${r.status}`);
    report = await r.json();
  } catch (e) {
    if (token !== runToken) return;
    if (!silent) {
      showError(`could not load demo report: ${e}`);
      finishWith(token, "error", "error");
    }
    return;
  }
  if (token !== runToken) return;

  if (report.raw_text && !el.ideaInput.value.trim()) {
    el.ideaInput.value = report.raw_text;
  }
  el.resultsSub.textContent = "demo replay";

  // Synthesize per-stage detail from the final report and animate the timeline.
  await animateStagesFromReport(report, token, silent);
  if (token !== runToken) return;
  renderReport(report);
  if (!silent) finishWith(token, "done", "complete");
  else setStatus("demo loaded", "done");
}

// Step through the 7 stages with a short delay each, synthesizing detail
// payloads from the final report so the timeline tells the story.
async function animateStagesFromReport(report, token, silent) {
  const markets = report.markets || [];
  const synthesized = {
    decompose: deriveDecomposeDetail(report),
    resolve: { markets: markets.map((m) => ({ iso: m.market, label: m.label })) },
    series_build: {
      built: markets.length * 2,
      dropped: (report.dropped_series || []).length,
    },
    forecast: {
      forecasts: markets.length,
      drivers: markets.reduce((n, m) => n + (m.top_drivers || []).length, 0),
    },
    supply: { note: report.limitation || "v1 neutral stub (0.5)" },
    score: { ranked: markets.length },
    report: { markets: markets.length },
  };

  const step = silent ? 0 : 230;
  for (let i = 0; i < STAGES.length; i++) {
    if (token !== runToken) return;
    const key = STAGES[i].key;
    setStageStatus(key, "running");
    if (step) await sleep(step);
    if (token !== runToken) return;
    renderStageDetail(key, synthesized[key] || {});
    setStageStatus(key, "done");
  }
}

function deriveDecomposeDetail(report) {
  // The bundled demo report has no primitive breakdown, so present the markets'
  // shared driver vocabulary as a stand-in primitive summary.
  return {
    note: report.raw_text || "decomposed idea",
    derived: true,
  };
}

// =============================================================================
// Stage envelope handling (the SSE contract: {event, data})
// =============================================================================

function envelopeIsDone(payload) {
  const ev = (payload.event || payload.stage || "").toLowerCase();
  return ev === "done" || payload.done === true;
}

// Route one {event, data} envelope to the right stage renderer.
function handleStageEnvelope(payload) {
  if (!payload) return;
  let key = (payload.event || payload.stage || "").toLowerCase();
  key = STAGE_ALIASES[key] || key;
  const data = payload.data !== undefined ? payload.data : payload;

  if (key === "report" || data.report_json || data.markets) {
    const report = data.report_json || (data.markets ? data : null);
    if (report && report.markets) {
      renderStageDetail("report", { markets: report.markets.length });
      completeStage("report", false);
      renderReport(report);
      return;
    }
  }

  if (!(key in STAGE_INDEX)) return;
  renderStageDetail(key, data);
  completeStage(key);
}

// Render the detail block for one stage from its data payload.
function renderStageDetail(key, data) {
  const host = $(`detail-${key}`);
  if (!host) return;
  let html = "";
  switch (key) {
    case "decompose":
      html = detailDecompose(data);
      break;
    case "resolve":
      html = detailResolve(data);
      break;
    case "series_build":
      html = detailSeries(data);
      break;
    case "forecast":
      html = detailForecast(data);
      break;
    case "supply":
      html = detailSupply(data);
      break;
    case "score":
      html = detailScore(data);
      break;
    case "report":
      html = detailReport(data);
      break;
  }
  if (html) host.innerHTML = html;
}

function detailDecompose(data) {
  const prims = data.primitives || data.decomposition?.primitives || [];
  if (!prims.length) {
    if (data.note) return `<span class="detail-stat">${esc(data.note)}</span>`;
    return "";
  }
  return prims
    .map((p) => {
      const seed = (p.seed_keywords || []).slice(0, 8);
      const drivers = p.driver_keywords || [];
      const cats = p.sybilion_driver_categories || [];
      const weight =
        typeof p.weight === "number" ? `${Math.round(p.weight * 100)}%` : "";
      return `
      <div class="prim-block">
        <div class="prim-head">
          <span class="prim-label">${esc(p.label || p.id || "primitive")}</span>
          <span class="prim-weight">${weight}</span>
        </div>
        <div class="detail-label">seed keywords</div>
        <div class="kw-list">${seed.map((k) => `<span class="kw">${esc(k)}</span>`).join("")}</div>
        ${
          drivers.length
            ? `<div class="detail-label">driver keywords</div>
               <div class="kw-list">${drivers.map((k) => `<span class="kw kw-driver">${esc(k)}</span>`).join("")}</div>`
            : ""
        }
        ${
          cats.length
            ? `<div class="detail-label">driver categories</div>
               <div class="kw-list">${cats.map((c) => `<span class="kw kw-cat">#${esc(c)}</span>`).join("")}</div>`
            : ""
        }
      </div>`;
    })
    .join("");
}

function detailResolve(data) {
  const markets = data.markets || [];
  if (!markets.length) {
    const n = data.count || data.n;
    return n ? `<span class="detail-stat"><b>${n}</b> markets</span>` : "";
  }
  const tags = markets
    .map((m) => {
      const iso = typeof m === "string" ? m : m.iso || m.market || "";
      const label = typeof m === "string" ? m : m.label || iso;
      return `<span class="kw">${esc(label)}${iso && iso !== label ? ` <span class="market-iso">${esc(iso)}</span>` : ""}</span>`;
    })
    .join("");
  return `<span class="detail-stat"><b>${markets.length}</b> candidate markets</span>
          <div class="kw-list">${tags}</div>`;
}

function detailSeries(data) {
  const built = num(data.built ?? data.series ?? data.n_built);
  const dropped = num(data.dropped ?? data.n_dropped ?? data.dropped_series);
  const parts = [];
  if (built !== null) parts.push(stat("series built", built));
  if (dropped !== null) parts.push(stat("dropped", dropped));
  return parts.join("");
}

function detailForecast(data) {
  const fc = num(data.forecasts ?? data.n_forecasts ?? data.count);
  const drivers = num(data.drivers ?? data.n_drivers ?? data.driver_count);
  const parts = [];
  if (fc !== null) parts.push(stat("forecasts", fc));
  if (drivers !== null) parts.push(stat("drivers", drivers));
  return parts.join("");
}

function detailSupply(data) {
  return `<span class="detail-stat">${esc(data.note || "supply stubbed at neutral 0.5 (v1)")}</span>`;
}

function detailScore(data) {
  const rankingLen = Array.isArray(data.ranking) ? data.ranking.length : undefined;
  const ranked = num(data.ranked ?? data.n_ranked ?? rankingLen);
  return ranked !== null ? stat("markets ranked", ranked) : "";
}

function detailReport(data) {
  const m = num(data.markets ?? data.n_markets);
  return m !== null ? stat("markets reported", m) : "";
}

function stat(label, value) {
  return `<span class="detail-stat"><b>${esc(value)}</b> ${esc(label)}</span>`;
}

// =============================================================================
// Results: ranked market cards
// =============================================================================

function renderReport(report) {
  destroyCharts();
  el.results.innerHTML = "";
  const markets = report.markets || [];
  el.resultsEmpty.classList.toggle("hidden", markets.length > 0);

  if (!markets.length) {
    el.resultsSub.textContent = "no markets ranked";
    return;
  }
  el.resultsSub.textContent = `${markets.length} market${markets.length === 1 ? "" : "s"} ranked`;

  markets.forEach((m, i) => {
    const card = buildMarketCard(m, i + 1);
    el.results.appendChild(card.node);
    // Charts must be drawn after the node is in the DOM (uPlot needs width).
    if (card.draw) {
      requestAnimationFrame(card.draw);
    }
  });

  const dropped = report.dropped_series || [];
  if (dropped.length) {
    const note = document.createElement("div");
    note.className = "dropped-note";
    note.textContent = `${dropped.length} series dropped before forecasting (insufficient history).`;
    el.results.appendChild(note);
  }
}

function buildMarketCard(m, rank) {
  const verdict = (m.verdict || "skip").toLowerCase();
  const node = document.createElement("article");
  node.className = "card";

  const slope = m.demand_slope;
  const slopeClass = slope > 0 ? "pos" : slope < 0 ? "neg" : "";
  const drivers = (m.top_drivers || []).slice(0, 5);
  const maxDriver = drivers.reduce((mx, d) => Math.max(mx, Math.abs(d.weight || 0)), 0) || 1;
  const hostId = chartId(m);

  node.innerHTML = `
    <div class="card-top">
      <div class="card-title">
        <span class="rank-badge">#${rank}</span>
        <span class="market-name">${esc(m.label || m.market || "—")}<span class="market-iso">${esc(m.market || "")}</span></span>
      </div>
      <span class="verdict verdict-${verdict}">${verdictEmoji(verdict)} ${esc(verdict)}</span>
    </div>
    <div class="card-body">
      <div class="metrics">
        ${metric("composite", fmt(m.composite_score, 2))}
        ${metric("demand slope", signed(m.demand_slope), slopeClass)}
        ${metric("convexity", signed(m.demand_convexity))}
        ${metric("uncertainty", fmt(m.uncertainty, 2))}
        ${metric("driver robustness", fmt(m.driver_robustness, 2))}
      </div>

      <div class="chart-wrap">
        <div class="chart-host" id="${hostId}"></div>
        <div class="chart-legend">
          <span class="lg"><span class="swatch swatch-history"></span> History (actual)</span>
          <span class="lg"><span class="swatch swatch-median"></span> Median forecast</span>
          <span class="lg"><span class="swatch swatch-band80"></span> 80% band</span>
          <span class="lg"><span class="swatch swatch-band90"></span> 90% band</span>
        </div>
      </div>

      ${
        drivers.length
          ? `<div class="drivers">
              <div class="drivers-head">
                Top drivers
                <span class="drivers-flag">exploratory · low-confidence</span>
              </div>
              ${drivers
                .map((d) => {
                  const w = Math.abs(d.weight || 0);
                  const pct = Math.max(4, Math.round((w / maxDriver) * 100));
                  return `<div class="driver-row">
                      <span class="driver-name" title="${esc(d.name || "")}">${esc(d.name || "?")}</span>
                      <span class="driver-weight">${fmt(d.weight, 1)}</span>
                      <div class="driver-bar"><span style="width:${pct}%"></span></div>
                    </div>`;
                })
                .join("")}
            </div>`
          : ""
      }

      ${
        (m.flags || []).length
          ? `<div class="flags">${(m.flags || []).map((f) => `<span class="flag">${esc(f)}</span>`).join("")}</div>`
          : ""
      }

      ${m.rationale ? `<div class="rationale">${esc(m.rationale)}</div>` : ""}
    </div>`;

  const draw = () => drawForecastChart(m, hostId);
  return { node, draw };
}

function metric(label, value, cls = "") {
  return `<div class="metric">
      <span class="m-label">${esc(label)}</span>
      <span class="m-value ${cls}">${esc(value)}</span>
    </div>`;
}

function verdictEmoji(v) {
  return v === "enter" ? "🟢" : v === "wait" ? "🟡" : "🔴";
}

function chartId(m) {
  return `chart-${(m.market || "x").replace(/[^a-z0-9]/gi, "")}-${Math.random().toString(36).slice(2, 7)}`;
}

// ----- chart palette: history (blue) flows into the orange forecast fan ------
const HISTORY_STROKE = "#6ea8fe"; // blue — actual history line
const MEDIAN_STROKE = "#f5a04a"; // orange — median (p50) forecast line
const BAND80_FILL = "rgba(245, 160, 74, 0.26)"; // stronger 80% band (p10–p90)
const BAND90_FILL = "rgba(245, 160, 74, 0.11)"; // fainter 90% band (p05–p95)

// ----- uPlot fan chart: history → median, with 80% + 90% forecast bands -----
//
// Everything lives on ONE shared monthly x-axis (history months, chronological,
// then forecast months). Degrades gracefully:
//   * no history  -> forecast-only fan (history series is all-null)
//   * no p05/p95  -> only the 80% band is drawn (the prior behaviour)
//   * no uPlot    -> a text trajectory fallback
function drawForecastChart(m, hostId) {
  const el2 = document.getElementById(hostId);
  if (!el2) return;

  const history = m.history || {};
  const p50 = m.p50_trajectory || {};
  const p10 = m.p10_band || {};
  const p90 = m.p90_band || {};
  const p05 = m.p05_band || {};
  const p95 = m.p95_band || {};

  const histMonths = sortedMonths(history);
  const fcMonths = sortedMonths(p50);

  if (!histMonths.length && !fcMonths.length) {
    el2.innerHTML = `<div class="dropped-note">no forecast available</div>`;
    return;
  }
  if (typeof uPlot === "undefined") {
    // Chart lib failed to load (offline/CDN blocked) — degrade to a text band.
    el2.innerHTML = `<div class="dropped-note">${esc(textTrajectory(m, histMonths, fcMonths))}</div>`;
    return;
  }

  // Shared x-axis: history months first, then any forecast months not already
  // present in history (so overlaps collapse onto one column).
  const seen = new Set(histMonths);
  const months = histMonths.concat(fcMonths.filter((mo) => !seen.has(mo)));
  const xs = months.map((mo) => monthToUnix(mo));

  const hasHistory = histMonths.length > 0;
  const hasForecast = fcMonths.length > 0;
  const has90 = hasForecast && Object.keys(p05).length > 0 && Object.keys(p95).length > 0;

  // History line: actual values on history months, null elsewhere.
  const histLine = months.map((mo) => (mo in history ? history[mo] : null));

  // Bridge the median (and bands) from the last history point so the fan
  // visually connects to the history line rather than starting in mid-air.
  const lastHist = hasHistory ? histMonths[histMonths.length - 1] : null;
  const bridgeVal = lastHist !== null ? history[lastHist] : null;
  const bridge = (band, mo, fallback) => {
    if (mo in band) return band[mo];
    if (mo === lastHist && bridgeVal !== null) return fallback ?? bridgeVal;
    return null;
  };

  const medLine = months.map((mo) => bridge(p50, mo, bridgeVal));
  const lo80 = months.map((mo) => bridge(p10, mo, bridgeVal));
  const hi80 = months.map((mo) => bridge(p90, mo, bridgeVal));
  const lo90 = months.map((mo) => bridge(p05, mo, bridgeVal));
  const hi90 = months.map((mo) => bridge(p95, mo, bridgeVal));

  const width = Math.max(260, el2.clientWidth || 320);

  // Series layout (and matching data column order):
  //   0 x
  //   1 history (blue line)
  //   2 p05 (90% lower, transparent)   3 p95 (90% upper, transparent)
  //   4 p10 (80% lower, transparent)   5 p90 (80% upper, transparent)
  //   6 p50 (orange median line)
  // Bands are filled upper->lower; the 90% band is declared first so it paints
  // behind the stronger 80% band.
  const data = [xs, histLine, lo90, hi90, lo80, hi80, medLine];
  const hidden = { stroke: "transparent", width: 0, points: { show: false }, fill: "transparent" };

  const series = [
    {},
    {
      label: "history",
      stroke: HISTORY_STROKE,
      width: 2,
      points: { show: false },
      fill: "transparent",
    },
    { label: "p05", ...hidden },
    { label: "p95", ...hidden },
    { label: "p10", ...hidden },
    { label: "p90", ...hidden },
    {
      label: "p50",
      stroke: MEDIAN_STROKE,
      width: 2,
      points: { show: false },
      fill: "transparent",
    },
  ];

  const bands = [];
  if (has90) bands.push({ series: [3, 2], fill: BAND90_FILL }); // p95 over p05
  if (hasForecast) bands.push({ series: [5, 4], fill: BAND80_FILL }); // p90 over p10

  const opts = {
    width,
    height: 150,
    cursor: { show: true },
    legend: { show: false },
    scales: { x: { time: true }, y: { range: yRange } },
    axes: [axisX(), axisY()],
    series,
    bands,
  };

  el2.innerHTML = "";
  // eslint-disable-next-line no-undef
  const chart = new uPlot(opts, data, el2);
  charts.push(chart);
}

// Chronologically-sorted month keys of a {YYYY-MM-01: value} map.
function sortedMonths(map) {
  return Object.keys(map || {}).sort();
}

// "YYYY-MM-01" -> unix seconds (UTC midnight), for uPlot's time x-scale.
function monthToUnix(mo) {
  return Math.floor(new Date(mo + "T00:00:00Z").getTime() / 1000);
}

// Pad the 0–1 demand index so lines/bands never hug the frame; clamp to [0, 1].
function yRange(u, dataMin, dataMax) {
  if (dataMin == null || dataMax == null) return [0, 1];
  const pad = Math.max(0.02, (dataMax - dataMin) * 0.12);
  return [Math.max(0, dataMin - pad), Math.min(1, dataMax + pad)];
}

function textTrajectory(m, histMonths, fcMonths) {
  const parts = [];
  const history = m.history || {};
  const p50 = m.p50_trajectory || {};
  if (histMonths.length) {
    const h0 = fmt(history[histMonths[0]], 2);
    const h1 = fmt(history[histMonths[histMonths.length - 1]], 2);
    parts.push(`history ${h0} → ${h1} (${histMonths.length} mo)`);
  }
  if (fcMonths.length) {
    const f0 = fmt(p50[fcMonths[0]], 2);
    const f1 = fmt(p50[fcMonths[fcMonths.length - 1]], 2);
    parts.push(`p50 forecast ${f0} → ${f1} (${fcMonths.length} mo)`);
  }
  return `${parts.join(" · ")} (chart lib unavailable)`;
}

function axisX() {
  return {
    stroke: "#5d6b8a",
    grid: { stroke: "rgba(31, 42, 68, 0.6)", width: 1 },
    ticks: { stroke: "rgba(31, 42, 68, 0.6)", width: 1 },
    space: 56,
    // Month labels like "Jan 25" (short month + 2-digit year) on the UTC axis.
    values: (u, splits) =>
      splits.map((s) => {
        const d = new Date(s * 1000);
        const mon = d.toLocaleDateString("en-US", { month: "short", timeZone: "UTC" });
        const yr = String(d.getUTCFullYear()).slice(2);
        return `${mon} ${yr}`;
      }),
    font: "11px Inter, sans-serif",
  };
}

function axisY() {
  return {
    stroke: "#5d6b8a",
    grid: { stroke: "rgba(31, 42, 68, 0.6)", width: 1 },
    ticks: { stroke: "rgba(31, 42, 68, 0.6)", width: 1 },
    size: 58,
    label: "demand index (0-1, relative)",
    labelSize: 14,
    labelFont: "10px Inter, sans-serif",
    font: "11px Inter, sans-serif",
  };
}

function destroyCharts() {
  while (charts.length) {
    const c = charts.pop();
    try {
      c.destroy();
    } catch {
      /* already gone */
    }
  }
}

// =============================================================================
// Errors
// =============================================================================

function showError(message) {
  destroyCharts();
  el.resultsEmpty.classList.add("hidden");
  el.results.innerHTML = `<div class="error-banner">⚠ ${esc(message)}</div>`;
  el.resultsSub.textContent = "error";
}

// =============================================================================
// Small utilities
// =============================================================================

function safeParse(s) {
  if (typeof s !== "string" || !s.length) return null;
  try {
    return JSON.parse(s);
  } catch {
    return null;
  }
}

function num(v) {
  if (v === null || v === undefined) return null;
  const n = Number(v);
  return Number.isFinite(n) ? n : null;
}

function fmt(v, digits = 2) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  const n = Number(v);
  if (Math.abs(n) < 1e-9) return "0";
  return n.toFixed(digits);
}

function signed(v) {
  if (v === null || v === undefined || !Number.isFinite(Number(v))) return "—";
  const n = Number(v);
  if (Math.abs(n) < 1e-9) return "0";
  const s = n.toFixed(Math.abs(n) < 0.01 ? 4 : 3);
  return n > 0 ? `+${s}` : s;
}

function esc(s) {
  return String(s ?? "").replace(
    /[&<>"']/g,
    (c) =>
      ({
        "&": "&amp;",
        "<": "&lt;",
        ">": "&gt;",
        '"': "&quot;",
        "'": "&#39;",
      })[c]
  );
}

function sleep(ms) {
  return new Promise((r) => setTimeout(r, ms));
}
