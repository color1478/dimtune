/* DimTune studio - app control logic.
 *
 * Server calls: /api/session, /intent, /api/candidates, /api/evaluate (per config),
 * /api/policy (RL prediction), /api/explain (the shown config, memoized).
 * The weight sliders rescore in the browser with the same formula the server
 * uses (DimTuneViz.reward); only the policy is re-asked, debounced.
 */
(function () {
"use strict";

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const pct = (v) => (100 * v).toFixed(0) + "%";
const f2 = (v) => (v == null ? "—" : (+v).toFixed(2));
const f3 = (v) => (v == null ? "—" : (+v).toFixed(3));
const PT = (p) => DimTuneViz.paramText(p);
const keyOf = (c) => c.method + "|" + PT(c.params);

// Short label on the chip, a full sentence in the input.
const EXAMPLES = [
  { k: "Separate clusters", t: "make the clusters clearly separated" },
  { k: "Global distances", t: "keep the overall distance relationships" },
  { k: "Fine neighbours", t: "I want fine neighbourhood detail" },
  { k: "Low distortion", t: "trustworthy with little distortion" },
];

const PRED_COLOR = "#e34948";

/* Short metric headers - they must fit one line in a narrow rail. */
const SHORT_METRIC = {
  trustworthiness: "Trust",
  continuity: "Cont.",
  knn_accuracy: "kNN",
  distance_correlation: "Dist.",
};
function shortMetric(m) {
  return SHORT_METRIC[m] || st.catalog.tokens.metric_labels[m].replace(/\s*[(（].*$/, "");
}


/* Metrics are named, not paraphrased: a gloss like "how close points relate"
   does not tell you which metric moved. Full names come from the server
   (tokens.metric_labels); these are the short forms for tight spots.
   PARAM_HINT states the usual tendency only ("usually"), since the effect is
   data-dependent and the UI must not promise more. */
const MET_SHORT = {
  trustworthiness: "Trustworthiness", continuity: "Continuity",
  knn_accuracy: "kNN accuracy", distance_correlation: "Distance correlation",
};
/* Real abbreviations, for segments too narrow for the full name. Better a
   short form than a name cut mid-word ("Co…"). */
const MET_ABBR = {
  trustworthiness: "Trust", continuity: "Cont.",
  knn_accuracy: "kNN", distance_correlation: "Dist.",
};
/** Full metric name as the server labels it, with a local fallback. */
function metName(m) {
  return (st.catalog && st.catalog.tokens.metric_labels[m]) || MET_SHORT[m] || m;
}
const PARAM_HINT = {
  n_neighbors: "larger usually takes in a wider neighbourhood",
  min_dist: "larger usually spreads points out",
  perplexity: "larger usually takes in a wider neighbourhood",
  early_exaggeration: "larger usually pushes clusters apart early on",
};

const st = {
  catalog: null,
  source: "builtin",
  sessionId: null,
  dataset: null,
  intentText: "",
  weights: {},          // live weights (slider-editable)
  weightsEdited: false, // set by hand? then Show must not overwrite it
  intentWeights: {},    // what the intent sentence produced
  pool: [],             // every evaluated config {method, params, metrics, reward, thumb, q?, visited?}
  showing: null,        // keyOf the config drawn large in B
  detail: null,         // /api/explain payload for the shown config
  pred: null,           // the RL policy's predicted config key, or null
  trajectory: [],       // the policy's grid walk [{method, params, reward}]
  sel: [],              // D-panel pins, ordered list of keys
  details: {},          // keyOf -> /api/explain result (memoized per session run)
  view: "main",         // which figure is on screen: main | core
  featName: null,       // variable shown in the distribution panel
  profSort: "abs",      // cluster-character sort: abs | high | low | name | cluster
  overlay: null,        // open overlay: compare | corr | interp | detail
  candSort: null,       // candidate table sort column
  candDesc: true,       // descending?
  cmpParam: null,       // parameter chosen in the compare overlay
  policyOn: false,
  profile: null,       // raw-data profile shown before any run
  busy: false,
};

/* ---------------------------------------------------------------- helpers */
async function api(path, body, isForm) {
  const opt = isForm ? { method: "POST", body: body }
                     : { method: "POST", headers: { "Content-Type": "application/json" },
                         body: JSON.stringify(body) };
  const res = await fetch(path, body === undefined ? undefined : opt);
  if (!res.ok) {
    let detail = res.statusText;
    try { detail = (await res.json()).detail || detail; } catch (e) { /* non-JSON */ }
    throw new Error(detail);
  }
  return res.json();
}

function setMsg(text, isError) {
  $("msg").textContent = text || "";
  $("msg").classList.toggle("error", !!isError);
}

function setProgress(done, total, label) {
  if (total == null) { $("progress").hidden = true; return; }
  $("progress").hidden = false;
  $("bar-fill").style.width = (100 * done / total).toFixed(1) + "%";
  $("progress-text").textContent = done + " / " + total + (label ? " · " + label : "");
}

function busy(on, label) {
  st.busy = on;
  $("run").disabled = on;
  $("ex-run").disabled = on;
  $("run-label").textContent = on ? (label || "Working…") : "Show";
  $("run-count").hidden = on;
}

function methodColor(m) {
  return st.catalog.tokens.method_colors[m] || st.catalog.tokens.other;
}

function findCand(key) { return st.pool.find((c) => keyOf(c) === key); }
function bestCand() {
  return st.pool.slice().sort((a, b) => b.reward - a.reward)[0] || null;
}

function thumbPalette(c) {
  const T = st.catalog.tokens;
  return c.thumb.cluster.map((k) =>
    (k >= 0 && k < T.categorical.length ? T.categorical[k] : T.other));
}

/* ---------------------------------------------------------------- boot(A) */
async function boot() {
  st.catalog = await api("/api/catalog");
  st.policyOn = st.catalog.policy_available;
  st.intentWeights = uniformWeights();
  st.weights = Object.assign({}, st.intentWeights);

  const sel = $("ds-select");
  const g1 = document.createElement("optgroup"); g1.label = "Built-in";
  st.catalog.builtin.forEach((n) => g1.appendChild(new Option(n, n)));
  const g2 = document.createElement("optgroup"); g2.label = "OpenML";
  st.catalog.openml.forEach((d) => g2.appendChild(new Option(d.name + "  ·  " + d.domain + "  ·  " + d.shape, d.name)));
  sel.append(g1, g2);
  sel.value = "wine";
  sel.addEventListener("change", () => {
    st.sessionId = null; st.profile = null; updateHints(); loadProfile();
  });
  $("csv").addEventListener("change", () => { st.sessionId = null; });
  $("label-col").addEventListener("change", () => { st.sessionId = null; });

  $("intent-examples").innerHTML = EXAMPLES.map((e) =>
    '<button type="button" aria-pressed="false" data-t="' + esc(e.t) + '" title="' + esc(e.t) + '">' +
    esc(e.k) + "</button>").join("");
  $("intent-examples").addEventListener("click", (e) => {
    if (!e.target.dataset.t) return;
    $("intent").value = e.target.dataset.t;
    syncIntentChips();
  });
  $("intent").addEventListener("input", () => {
    /* a new sentence proposes the weights again */
    st.weightsEdited = false;
    syncIntentChips();
  });

  $("method-checks").innerHTML = Object.keys(st.catalog.search_space).map((m) =>
    '<label><input type="checkbox" value="' + m + '" checked>' +
    '<span class="dot" style="display:inline-block;width:8px;height:8px;border-radius:50%;background:' +
    methodColor(m) + '"></span>' + m.toUpperCase() + "</label>").join("");
  $("method-checks").addEventListener("change", updateHints);
  $("per-method").addEventListener("change", updateHints);
  if (st.policyOn) $("policy-wrap").hidden = false;

  document.querySelectorAll("[data-src]").forEach((b) => b.addEventListener("click", () => {
    st.source = b.dataset.src;
    document.querySelectorAll("[data-src]").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
    $("src-builtin").hidden = st.source !== "builtin";
    $("src-upload").hidden = st.source !== "upload";
    st.sessionId = null;
    st.profile = null;
    if (st.source === "builtin") loadProfile(); else renderD();
  }));

  $("run").addEventListener("click", run);
  $("reset-w").addEventListener("click", () => {
    st.weightsEdited = false;
    st.weights = Object.assign({}, st.intentWeights);
    renderSliders();
    rescore();
  });
  renderSliders();

  $("ex-method").innerHTML = Object.keys(st.catalog.search_space)
    .map((m) => '<option value="' + m + '">' + m.toUpperCase() + "</option>").join("");
  $("ex-method").addEventListener("change", buildExpertParams);
  $("ex-run").addEventListener("click", runExpert);
  buildExpertParams();

  /* B: view switch + core-cut */
  document.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", () => {
    st.view = b.dataset.view;
    document.querySelectorAll("[data-view]").forEach((o) => o.setAttribute("aria-pressed", String(o === b)));
    $("plot-main").hidden = st.view !== "main";
    $("plot-core").hidden = st.view !== "core";
    $("corecut-wrap").hidden = st.view !== "core";
    if (st.view !== "main") {      /* selection is drawn on the main view only */
      DimTuneViz.setDragMode("zoom");
      document.querySelectorAll("[data-drag]").forEach((o) =>
        o.setAttribute("aria-pressed", String(o.dataset.drag === "zoom")));
    }
    $("ccard").hidden = true;
    updateCaption();
  }));
  $("core-cut").addEventListener("input", (e) => {
    $("core-cut-v").textContent = (+e.target.value).toFixed(2);
    DimTuneViz.setCoreCut(e.target.value);
    updateCaption();
  });

  /* B: drag = zoom | select, brushing summary, cluster card */
  document.querySelectorAll("[data-drag]").forEach((b) => b.addEventListener("click", () => {
    if (b.dataset.drag === "select" && st.view !== "main") return;
    DimTuneViz.setDragMode(b.dataset.drag);
    document.querySelectorAll("[data-drag]").forEach((o) =>
      o.setAttribute("aria-pressed", String(o.dataset.drag === DimTuneViz.getDragMode())));
  }));
  $("plot-main").addEventListener("dimtune:brush", renderSelbar);
  $("plot-main").addEventListener("dimtune:cluster", (e) => showClusterCard(e.detail));

  /* summary (LLM slot) */
  /* data panels */
  $("feat-pick").addEventListener("change", () => { st.featName = $("feat-pick").value; renderHist(); });
  $("prof-sort").addEventListener("change", (e) => { st.profSort = e.target.value; renderProfile(); });
  $("corr-big").addEventListener("click", showCorrOverlay);
  $("interp-open").addEventListener("click", showInterpOverlay);
  $("cmp-open").addEventListener("click", showCompareOverlay);

  /* overlay */
  const closeOverlay = () => { $("overlay").hidden = true; st.overlay = null; };
  $("overlay-close").addEventListener("click", closeOverlay);
  $("overlay").addEventListener("click", (e) => { if (e.target === $("overlay")) closeOverlay(); });
  $("overlay-body").addEventListener("dimtune:select", (e) => showOverlay(e.detail));

  updateHints();
  loadProfile();
}

/** Mark the example chip that matches what is in the input. */
function syncIntentChips() {
  const v = $("intent").value.trim();
  $("intent-examples").querySelectorAll("[data-t]").forEach((b) => {
    b.setAttribute("aria-pressed", String(b.dataset.t === v));
  });
}

function uniformWeights() {
  const w = {};
  st.catalog.metrics.forEach((m) => { w[m] = 1 / st.catalog.metrics.length; });
  return w;
}

function selectedMethods() {
  return Array.from($("method-checks").querySelectorAll("input:checked")).map((i) => i.value);
}

function updateHints() {
  // Show the run size on the button only. Grid sizes differ per method, so count.
  const per = +$("per-method").value;
  const n = selectedMethods().reduce((sum, m) => {
    const space = st.catalog.search_space[m] || {};
    const grid = Object.values(space).reduce((a, v) => a * v.length, 1);
    return sum + Math.min(per, grid);
  }, 0);
  $("run-count").textContent = n ? " · " + n : "";
}

/* Never fabricate a result before the user runs one. Show what does not depend
   on a projection instead - variable distributions and correlations. Those are
   properties of the raw matrix, identical for every config. Cluster character
   comes from the blobs on screen, so it fills in only after a run. */
async function loadProfile() {
  if (st.busy || st.source !== "builtin") return;
  if (!st.catalog.builtin.includes($("ds-select").value)) return;
  busy(true, "Reading data…");
  try {
    await ensureSession();
    st.profile = await api("/api/profile", { session_id: st.sessionId });
    $("topmeta").innerHTML = DimTuneViz.summary({
      dataset: st.dataset, intent: { text: $("intent").value.trim() },
    });
    renderD();
    setMsg("");
  } catch (e) {
    st.profile = null;
    setMsg("");
  } finally {
    busy(false);
  }
}

/* ---------------------------------------------------------------- the run */
async function ensureSession() {
  if (st.sessionId) return;
  const fd = new FormData();
  if (st.source === "upload") {
    const f = $("csv").files[0];
    if (!f) throw new Error("Pick a CSV file.");
    fd.append("file", f);
    fd.append("label_column", $("label-col").value.trim());
  } else {
    fd.append("dataset", $("ds-select").value);
  }
  setMsg("Loading data…");
  const res = await api("/api/session", fd, true);
  st.sessionId = res.session_id;
  st.dataset = res.dataset;
  $("advE").classList.remove("locked");
}

/** Evaluate a config if it isn't already in the pool; returns the pool entry. */
async function ensureCandidate(method, params, extra) {
  const probe = { method: method, params: params };
  let hit = findCand(keyOf(probe));
  if (!hit) {
    hit = await api("/api/evaluate", {
      session_id: st.sessionId, method: method, params: params, weights: st.weights,
    });
    /* /api/evaluate snaps params onto the grid — dedupe against the snapped key */
    const again = findCand(keyOf(hit));
    if (again) hit = again; else st.pool.push(hit);
  }
  if (extra) Object.assign(hit, extra);
  return hit;
}

async function run() {
  if (st.busy) return;
  busy(true, "Running…");
  setMsg("");
  try {
    await ensureSession();

    st.intentText = $("intent").value.trim();
    st.intentWeights = st.intentText
      ? (await api("/intent", { text: st.intentText })).weights
      : uniformWeights();
    /* If step 3 was adjusted by hand, run with those weights. The sentence only
       *proposes* weights; a run must not undo what the user set. */
    if (!st.weightsEdited) {
      st.weights = Object.assign({}, st.intentWeights);
      renderSliders();
    }

    const methods = selectedMethods();
    if (!methods.length) throw new Error("Pick at least one method to compare.");
    const { configs } = await api("/api/candidates",
      { methods: methods, per_method: +$("per-method").value });

    st.pool = []; st.pred = null; st.trajectory = []; st.sel = [];
    st.details = {}; st.detail = null; st.showing = null;
    DimTuneViz.clearSelection();
    st.interp = null;
    for (let i = 0; i < configs.length; i++) {
      setProgress(i, configs.length, configs[i].method.toUpperCase() + " evaluating");
      await ensureCandidate(configs[i].method, configs[i].params);
    }

    if (st.policyOn && $("use-policy").checked) {
      setProgress(configs.length, configs.length, "RL prediction");
      await refreshPolicy();
    }

    /* Seed the picks with the RL prediction, the argmax and runners-up - the
       shared-parameter matrix says nothing with fewer than two. */
    st.sel = [];
    if (st.pred) st.sel.push(st.pred);
    const b = bestCand();
    if (b && !st.sel.includes(keyOf(b))) st.sel.push(keyOf(b));
    for (const c of st.pool.slice().sort((x, y) => y.reward - x.reward)) {
      if (st.sel.length >= 3) break;
      if (!st.sel.includes(keyOf(c))) st.sel.push(keyOf(c));
    }

    setProgress(configs.length, configs.length, "cluster explanation");
    await showConfig(findCand(st.pred) || b, true);

    setProgress(null);
    renderAll();
    setMsg("");
  } catch (e) {
    setProgress(null);
    setMsg(e.message, true);
  } finally {
    busy(false);
  }
}

/* The RL prediction: rollout + per-candidate preference scores. */
async function refreshPolicy() {
  const res = await api("/api/policy", {
    session_id: st.sessionId,
    weights: st.weights,
    steps: 10,
    configs: st.pool.map((c) => ({ method: c.method, params: c.params })),
  });

  /* every config the policy visited becomes a (marked) pool member */
  for (const t of res.trajectory) {
    await ensureCandidate(t.method, t.params, { visited: true });
  }
  const p = await ensureCandidate(res.predicted.method, res.predicted.params, { visited: true });
  st.pred = keyOf(p);
  st.trajectory = res.trajectory;

  const qmap = new Map(res.scores.map((s) => [keyOf(s), s.q]));
  st.pool.forEach((c) => { const q = qmap.get(keyOf(c)); if (q != null) c.q = q; });
  /* configs added by the rollout itself have no score yet — one more pass */
  const missing = st.pool.filter((c) => c.q == null);
  if (missing.length) {
    const res2 = await api("/api/policy", {
      session_id: st.sessionId, weights: st.weights, steps: 1,
      configs: missing.map((c) => ({ method: c.method, params: c.params })),
    });
    const q2 = new Map(res2.scores.map((s) => [keyOf(s), s.q]));
    missing.forEach((c) => { const q = q2.get(keyOf(c)); if (q != null) c.q = q; });
  }
}

/* The prediction is a function of w: follow the sliders, but not every event. */
let policyTimer = null;
function schedulePolicyRefresh() {
  if (!(st.policyOn && $("use-policy").checked && st.sessionId && st.pool.length)) return;
  clearTimeout(policyTimer);
  policyTimer = setTimeout(async () => {
    try {
      const prevPred = st.pred;
      setMsg("Updating RL prediction…");
      await refreshPolicy();
      if (st.pred && !st.sel.includes(st.pred)) {
        st.sel = [st.pred].concat(st.sel.filter((k) => k !== prevPred));
      }
      renderAll();
      setMsg("");
    } catch (e) {
      setMsg("RL prediction update failed · " + e.message, true);
    }
  }, 700);
}

/* --------------------------------------------------- weights & expert(A) */
function rescore() {
  st.pool.forEach((c) => { c.reward = DimTuneViz.reward(c.metrics, st.weights); });
  queueRender();
  schedulePolicyRefresh();
}

/* Coalesce a slider drag into one repaint per frame (timer fallback for
   throttled background tabs). */
let renderQueued = false;
function queueRender() {
  if (renderQueued) return;
  renderQueued = true;
  const go = () => { if (!renderQueued) return; renderQueued = false; renderAll(); };
  requestAnimationFrame(go);
  setTimeout(go, 120);
}

/** Show what dominates even when the sliders are scrolled past. */
function renderWeightSummary() {
  const ms = st.catalog.metrics;
  const top = ms.slice().sort((a, b) => (st.weights[b] || 0) - (st.weights[a] || 0))[0];
  const uniform = ms.every((m) => Math.abs((st.weights[m] || 0) - 1 / ms.length) < 1e-6);
  $("w-summary").textContent = uniform
    ? "· all four equal"
    : "· " + metName(top) + " " + pct(st.weights[top] || 0);
}

function renderSliders() {
  $("sliders").innerHTML = st.catalog.metrics.map((m) =>
    '<div class="wrow"><span>' + esc(st.catalog.tokens.metric_labels[m]) + "</span>" +
    '<input type="range" min="0" max="100" step="1" data-w="' + m + '" value="' +
    Math.round(100 * (st.weights[m] || 0)) + '">' +
    '<output data-o="' + m + '">' + pct(st.weights[m] || 0) + "</output></div>").join("");
  $("sliders").oninput = (e) => {
    const key = e.target.dataset.w;
    if (!key) return;
    const raw = {};
    $("sliders").querySelectorAll("[data-w]").forEach((s) => { raw[s.dataset.w] = +s.value; });
    let total = Object.values(raw).reduce((a, b) => a + b, 0);
    if (total <= 0) { raw[key] = 1; total = 1; }
    st.catalog.metrics.forEach((m) => { st.weights[m] = raw[m] / total; });
    st.weightsEdited = true;
    $("sliders").querySelectorAll("[data-o]").forEach((o) => {
      o.textContent = pct(st.weights[o.dataset.o]);
    });
    renderWeightSummary();
    rescore();
  };
  renderWeightSummary();
}

function buildExpertParams() {
  const m = $("ex-method").value;
  const space = st.catalog.search_space[m], dflt = st.catalog.defaults[m] || {};
  const keys = Object.keys(space);
  $("ex-params").innerHTML = keys.length
    ? keys.map((k) =>
        '<label class="inline">' + esc(k) + '<select data-p="' + k + '">' +
        space[k].map((v) => '<option value="' + v + '"' +
          (String(v) === String(dflt[k]) ? " selected" : "") + ">" + v + "</option>").join("") +
        "</select></label>").join("")
    : '<p class="hint">No parameters</p>';
}

async function runExpert() {
  if (st.busy) return;
  if (!st.sessionId) { setMsg("Run the analysis first.", true); return; }
  busy(true, "Evaluating…");
  try {
    const method = $("ex-method").value;
    const params = {};
    $("ex-params").querySelectorAll("[data-p]").forEach((s) => {
      const raw = s.value;
      params[s.dataset.p] = raw === "" || isNaN(+raw) ? raw : +raw;
    });
    const c = await ensureCandidate(method, params, { expert: true });
    const k = keyOf(c);
    if (!st.sel.includes(k)) st.sel.unshift(k);
    await showConfig(c, true);
    renderAll();
    schedulePolicyRefresh();
    setMsg("");
  } catch (e) {
    setMsg(e.message, true);
  } finally {
    busy(false);
  }
}

/* ============================================= figure + candidate table */
async function showConfig(cfg, quiet) {
  if (!cfg) return;
  const c = findCand(keyOf(cfg)) || await ensureCandidate(cfg.method, cfg.params);
  const k = keyOf(c);
  if (!quiet) setMsg("Explaining clusters…");
  try {
    if (!st.details[k]) {
      st.details[k] = await api("/api/explain", {
        session_id: st.sessionId, method: c.method, params: c.params,
      });
    }
    st.detail = st.details[k];
    st.showing = k;
    renderCenter();
    if (!quiet) setMsg("");
  } catch (e) {
    setMsg(e.message, true);
  }
}

/** The payload shape every DimTuneViz panel understands. */
function payloadD() {
  const b = bestCand();
  return Object.assign({
    dataset: st.dataset,
    intent: { text: st.intentText, weights: st.weights },
    best: Object.assign({}, b, {
      selected_by: st.pred && b && keyOf(b) === st.pred ? "cql_policy" : "grid_argmax",
    }),
    candidates: st.pool.slice().sort((x, y) => y.reward - x.reward),
    interactive: true,
    _tokens: st.catalog.tokens,
  }, st.detail);
}

function renderCenter() {
  const has = !!(st.detail && st.pool.length);
  $("empty").hidden = has;
  $("figtools").hidden = !has;
  $("figbox").hidden = !has;
  if (!has) return;

  const D = payloadD();
  $("topmeta").innerHTML = DimTuneViz.summary(D);
  const P = DimTuneViz.panels;
  P.scatter($("plot-main"), D);
  P.corePlot($("plot-core"), D);
  P.colorModes($("color-modes"), D);
  updateCaption();
  renderExplain();
  renderParamBar();
  renderSelbar();
  if (st.ccardKey !== st.showing) $("ccard").hidden = true;
  renderInterp();
  renderStrip();
  renderTraj();
  renderCmpButton();
}

/** The caption changes with the view. */
function updateCaption() {
  if (!st.detail) return;
  const q = st.detail.clusters_quality || {}, cur = st.detail.showing;
  const isPred = st.showing === st.pred;
  const head = "<b>" + esc(cur.method.toUpperCase()) + "</b> · " + esc(PT(cur.params)) +
    (isPred ? ' · <b style="color:' + PRED_COLOR + '">RL prediction</b>' : "") +
    " · ";
  $("fig-cap").innerHTML = head + (st.view === "core"
    ? "mean coreness " + f2(q.mean_core) + " · edge cutoff " + f2(DimTuneViz.getCoreCut())
    : "k=" + q.k + " · silhouette " + f2(q.silhouette) + " · neighbours kept " + f2(q.mean_reliability) +
      (q.ari != null ? " · ARI " + f2(q.ari) : ""));
}

/* ------------------------------------------------ figure-area additions */
/** What the system proposes right now: the RL prediction, else the R argmax. */
function recCand() {
  return (st.pred && findCand(st.pred)) || bestCand();
}

/** Three gauges under the figure instead of prose: what was weighted (bar),
 *  where this config sits among candidates (axis), how far to trust it (meter). */
function renderExplain() {
  const el = $("explain");
  const cur = findCand(st.showing);
  if (!cur || !st.detail) { el.innerHTML = ""; return; }
  const ms = st.catalog.metrics;
  const T = st.catalog.tokens;
  const uniform = ms.every((m) => Math.abs((st.weights[m] || 0) - 1 / ms.length) < 1e-6);

  /* Row 1: intent -> weights. One stacked bar shows what was weighted most. */
  const segs = ms.map((m, i) => ({
    m: m, w: st.weights[m] || 0, label: metName(m),
    color: T.categorical[i % T.categorical.length],
  })).filter((x) => x.w > 0.001).sort((a, b) => b.w - a.w);
  const wbar = '<div class="xbar">' + segs.map((x) =>
    '<i style="width:' + (100 * x.w).toFixed(1) + "%;background:" + x.color + '" title="' +
    esc(x.label) + " " + pct(x.w) + '"><span>' + esc(x.label) + " " + pct(x.w) +
    "</span></i>").join("") + "</div>";
  /* Row 2: every candidate as a tick on the score axis, the current one bold. */
  const rs = st.pool.map((c) => c.reward);
  let lo = Math.min(...rs), hi = Math.max(...rs);
  if (hi - lo < 1e-9) { lo -= 0.005; hi += 0.005; }
  const at = (v) => (100 * (v - lo) / (hi - lo)).toFixed(1);
  const ranked = st.pool.slice().sort((a, b) => b.reward - a.reward);
  const rank = ranked.findIndex((c) => keyOf(c) === st.showing) + 1;
  const rec = recCand();
  const ticks = st.pool.map((c) => {
    const k = keyOf(c);
    const cls = k === st.showing ? " now" : (k === st.pred ? " pred" : "");
    return '<i class="tk' + cls + '" style="left:' + at(c.reward) + '%" title="' +
      esc(c.method.toUpperCase() + " " + PT(c.params)) + " R=" + f3(c.reward) + '"></i>';
  }).join("");
  const scale = '<div class="xscale"><span class="xs-lo">' + f3(lo) + "</span>" +
    '<span class="xs-track">' + ticks + "</span>" +
    '<span class="xs-hi">' + f3(hi) + "</span></div>";

  /* Row 3: trust. The share of points that lost their neighbours, as length. */
  const q = st.detail.clusters_quality || {};
  const lost = q.low_reliability_share;
  const warn = lost != null && lost > 0.25;
  const trust = lost == null ? "" :
    '<div class="xrow"><span class="xlab">Distortion</span>' +
    '<span class="xmeter' + (warn ? " warn" : "") + '"><i style="width:' +
    (100 * Math.min(1, lost)).toFixed(1) + '%"></i></span>' +
    '<span class="xval"><b>' + pct(lost) + "</b></span>" +
    (warn ? '<span class="xnote">distances unreliable</span>' : "") + "</div>";

  el.innerHTML =
    '<div class="xrow"><span class="xlab">Weights</span>' + wbar + "</div>" +
    '<div class="xrow"><span class="xlab">Score</span>' + scale +
      '<span class="xval"><b>' + f3(cur.reward) + "</b> · " + rank + "/" + st.pool.length +
      (rec && keyOf(rec) === st.showing ? " · recommended" : "") + "</span></div>" +
    trust;

  /* A fixed width fraction cannot know how long a name is ("Distance
     correlation" needs twice the room of "kNN"). Measure each segment and
     step the label down until it fits: full name -> abbreviation -> percent
     only -> nothing. The full name always stays in the tooltip. */
  el.querySelectorAll(".xbar > i").forEach((seg, k) => {
    const span = seg.querySelector("span");
    const x = segs[k];
    const fits = () => span.scrollWidth <= seg.clientWidth - 2;
    if (fits()) return;
    span.textContent = (MET_ABBR[x.m] || x.label) + " " + pct(x.w);
    if (fits()) return;
    span.textContent = pct(x.w);
    if (fits()) return;
    span.textContent = "";
  });
}

/** ① Step sliders for the shown method's parameters. Only grid values are
 *  offered: the server snaps every request onto the grid anyway
 *  (`_snap_params`), and grid configs are the ones that may be precomputed. */
function renderParamBar() {
  const bar = $("parambar");
  const cur = st.detail && st.detail.showing;
  if (!cur) { bar.hidden = true; return; }
  const space = st.catalog.search_space[cur.method] || {};
  const keys = Object.keys(space);
  bar.hidden = false;
  const head = '<div class="pb-head"><b>Parameters</b><span class="mchip"><span class="dot" style="background:' +
    methodColor(cur.method) + '"></span>' + esc(cur.method.toUpperCase()) + "</span>" +
    '<span class="pb-note">' + (keys.length
      ? "release to redraw with that config · steps are preset values"
      : "PCA has no parameters — pick another method in the table") + "</span></div>";
  bar.innerHTML = head + keys.map((k) => {
    const vals = space[k];
    const i = Math.max(0, vals.findIndex((v) => String(v) === String(cur.params[k])));
    return '<div class="prow"><span class="pname">' + esc(k) + "</span>" +
      '<input type="range" min="0" max="' + (vals.length - 1) + '" step="1" value="' + i + '" data-pk="' + k + '">' +
      '<output data-po="' + k + '">' + esc(vals[i]) + "</output>" +
      '<span class="phint">' + esc(PARAM_HINT[k] || "") + " · " + vals.join(" / ") + "</span></div>";
  }).join("");
  bar.oninput = (e) => {
    const k = e.target.dataset.pk;
    if (k) bar.querySelector('[data-po="' + k + '"]').textContent = space[k][+e.target.value];
  };
  bar.onchange = (e) => { if (e.target.dataset.pk) applyParams(cur.method, space); };
}

async function applyParams(method, space) {
  if (st.busy) return;
  const params = {};
  $("parambar").querySelectorAll("[data-pk]").forEach((r) => { params[r.dataset.pk] = space[r.dataset.pk][+r.value]; });
  busy(true, "Computing…");
  setMsg("Evaluating the config…");
  try {
    const c = await ensureCandidate(method, params, { manual: true });
    await showConfig(c, true);
    renderAll();
    schedulePolicyRefresh();
    setMsg("");
  } catch (e) {
    setMsg(e.message, true);
  } finally {
    busy(false);
  }
}

/** ② Summary of the brushed points, recomputed on every config switch —
 *  the selection is original row ids, so it follows the same points. */
function renderSelbar() {
  const bar = $("selbar");
  const sel = DimTuneViz.getSelection();
  const S = st.detail && st.detail.scatter;
  if (!sel || !S) { bar.hidden = true; return; }
  const idx = [];
  for (let i = 0; i < S.x.length; i++) if (sel.has(S.index[i])) idx.push(i);
  if (!idx.length) { bar.hidden = true; return; }
  const share = (arr) => {
    const m = new Map();
    arr.forEach((v) => m.set(v, (m.get(v) || 0) + 1));
    return Array.from(m.entries()).sort((a, b) => b[1] - a[1]).slice(0, 3)
      .map(([v, n]) => [v, n / arr.length]);
  };
  const rel = idx.reduce((a, i) => a + S.reliability[i], 0) / idx.length;
  const bits = ["<b>Selected " + idx.length.toLocaleString() + " points</b>"];
  if (S.label) bits.push("labels " + share(idx.map((i) => S.label[i])).map(([v, r]) => esc(v) + " " + pct(r)).join(" · "));
  bits.push("clusters " + share(idx.map((i) => S.cluster[i])).map(([v, r]) => "C" + v + " " + pct(r)).join(" · "));
  bits.push("mean neighbours kept " + f2(rel));
  bar.hidden = false;
  bar.innerHTML = "<span>" + bits.join(" &nbsp;·&nbsp; ") +
    ' <span class="sb-note">the same points stay marked across configs</span></span>' +
    '<button type="button" id="sel-clear">clear selection</button>';
  $("sel-clear").onclick = () => { DimTuneViz.clearSelection(); bar.hidden = true; };
}

/** Click a blob (colour = cluster) -> a small card built from the cluster
 *  explanation the server already computed for this picture. */
function showClusterCard(hit) {
  const card = $("ccard");
  if (!hit || DimTuneViz.getMode() !== "cluster" || !st.detail) { card.hidden = true; return; }
  const c = (st.detail.clusters || []).find((x) => x.id === hit.id);
  if (!c) { card.hidden = true; return; }
  const T = st.catalog.tokens;
  const col = hit.id >= 0 && hit.id < T.categorical.length ? T.categorical[hit.id] : T.other;
  /* Gauges, not prose - same diverging bars and scale as the character table. */
  const all = (st.detail.clusters || []).flatMap((x) => x.top_features.map((f) => Math.abs(f.effect)));
  const maxEff = Math.max(0.5, ...all);
  const feats = c.top_features.slice(0, 4).map((f) => {
    const w = (50 * Math.abs(f.effect) / maxEff).toFixed(1);
    const up = f.effect >= 0;
    return '<div class="cc-row"><span class="cc-n" title="' + esc(f.name) + '">' + esc(f.name) + "</span>" +
      '<span class="pp-bar"><u></u><i style="' + (up ? "left:50%;" : "right:50%;") + "width:" + w +
      "%;background:" + (up ? T.diverging.high : T.diverging.low) + '"></i></span>' +
      '<span class="pp-v ' + (up ? "up" : "dn") + '">' + (up ? "+" : "−") +
      f2(Math.abs(f.effect)) + "</span></div>";
  }).join("");

  /* The clicked point's own values - the card must say which point it was. */
  const S = st.detail.scatter || {};
  const i = hit.point;
  const ptRows = (i == null) ? "" :
    '<div class="cc-pt"><div class="cc-pth">Clicked point #' +
      (S.index ? S.index[i] : i) + "</div>" +
    (S.label ? '<div class="cc-ptr"><span>true label</span><b>' + esc(String(S.label[i])) + "</b></div>" : "") +
    '<div class="cc-ptr"><span>neighbours kept</span><b>' + pct(S.reliability[i]) + "</b></div>" +
    (S.core ? '<div class="cc-ptr"><span>cluster coreness</span><b>' + f2(S.core[i]) + "</b></div>" : "") +
    "</div>";

  const meter = (label, v, color) =>
    '<div class="cc-m"><span>' + label + "</span>" +
    '<span class="cc-mb"><i style="width:' + (100 * Math.min(1, v)).toFixed(0) +
    "%;background:" + color + '"></i></span>' +
    "<b>" + pct(v) + "</b></div>";

  card.innerHTML =
    '<div class="cc-head"><span class="dot" style="background:' + col + '"></span><b>Cluster C' + c.id +
    '</b><span class="cc-n2">' + c.size.toLocaleString() + " pts</span>" +
    '<button type="button" class="cc-x" aria-label="close">✕</button></div>' +
    '<div class="cc-meters">' +
      meter("Share", c.share, col) +
      (c.purity != null ? meter("Purity · " + esc(String(c.dominant_label)), c.purity, col) : "") +
      meter("Neighbours", c.reliability, "var(--series-1)") +
    "</div>" +
    '<div class="cc-sub"><span>low</span><span>what makes this cluster</span><span>high</span></div>' +
    feats +
    ptRows +
    '<div class="cc-foot">a different config gives different clusters' +
    ' <button type="button" class="link cc-more">full explanation</button></div>';
  card.hidden = false;
  st.ccardKey = st.showing;
  makeDraggable(card, card.querySelector(".cc-head"));
  card.querySelector(".cc-x").onclick = () => { card.hidden = true; };
  card.querySelector(".cc-more").onclick = () => { const k = findCand(st.showing); if (k) showOverlay(k); };
}

/** Summary: only values the system already computed go to the server; an
 *  LLM may turn them into prose but must not add numbers (src/dimtune/interpret.py). */
function interpFacts() {
  const cur = findCand(st.showing), D = st.detail;
  const ms = st.catalog.metrics;
  const top = ms.slice().sort((a, b) => (st.weights[b] || 0) - (st.weights[a] || 0))[0];
  const uniform = ms.every((m) => Math.abs((st.weights[m] || 0) - 1 / ms.length) < 1e-6);
  const ranked = st.pool.slice().sort((a, b) => b.reward - a.reward);
  const q = D.clusters_quality || {};
  return {
    dataset: { name: st.dataset && st.dataset.name, n: st.dataset && st.dataset.n, d: st.dataset && st.dataset.d },
    intent: uniform ? null : (st.intentText || "manually set weights"),
    top_metric: uniform ? null : { metric: top, phrase: metName(top), weight: st.weights[top] || 0 },
    config: {
      method: cur.method, params: cur.params, params_text: PT(cur.params), reward: cur.reward,
      rank: ranked.findIndex((c) => keyOf(c) === st.showing) + 1, n_candidates: st.pool.length,
      by_policy: st.showing === st.pred,
    },
    metrics: cur.metrics,
    quality: { k: q.k, silhouette: q.silhouette, mean_reliability: q.mean_reliability,
               low_reliability_share: q.low_reliability_share, ari: q.ari },
    clusters: (D.clusters || []).map((c) => ({
      id: c.id, size: c.size, share: c.share, dominant_label: c.dominant_label, purity: c.purity,
      reliability: c.reliability, top_features: c.top_features.slice(0, 3),
    })),
  };
}

async function runInterpret() {
  if (!st.detail || !findCand(st.showing)) return;
  const key = st.showing;
  const el = $("interp");
  if (el) el.innerHTML = '<p class="hint">Writing the summary…</p>';
  try {
    const r = await api("/api/interpret", { facts: interpFacts() });
    if (st.showing !== key) return;
    st.interp = { key: key, r: r };
    renderInterp();
  } catch (e) {
    if ($("interp")) $("interp").innerHTML = '<p class="hint">' + esc(e.message) + "</p>";
  }
}

/** Summary - an overlay like 'Picked configs', so it never covers the figure. */
function showInterpOverlay() {
  if (!st.detail) return;
  const cur = findCand(st.showing) || {};
  st.overlay = "interp";
  $("overlay-title").textContent = "Summary";
  $("overlay-sub").textContent =
    (cur.method || "").toUpperCase() + " · " + PT(cur.params || {});
  $("overlay").hidden = false;
  $("overlay-body").innerHTML =
    '<section><div class="interp-act">' +
      '<button class="secondary" id="interp-run">Write summary</button>' +
      '<span class="hint" style="margin:0">Built only from values already computed</span>' +
    '</div><div id="interp"></div></section>';
  $("overlay-body").scrollTop = 0;
  $("interp-run").addEventListener("click", runInterpret);
  renderInterp();
}

function renderInterp() {
  $("interp-open").disabled = !st.detail;
  const el = $("interp");
  if (!el) return;                       /* nothing to draw into when the overlay is closed */
  if (!st.interp || st.interp.key !== st.showing) {
    el.innerHTML = '<p class="hint">The picture on screen (' +
      esc((findCand(st.showing) || {}).method || "").toUpperCase() +
      ") — press <b>Write summary</b></p>";
    return;
  }
  const r = st.interp.r;
  el.innerHTML = '<ul class="interp-lines">' + r.lines.map((l) => "<li>" + esc(l) + "</li>").join("") + "</ul>" +
    '<p class="interp-src">' + (r.source === "template"
      ? "Before an LLM is connected — sentences built from the computed values. An LLM would write from the same facts."
      : "Written by an LLM from the computed values only") + "</p>" +
    '<details class="interp-prompt"><summary>facts sent to the LLM</summary><pre>' + esc(r.prompt) + "</pre></details>";
}

/* Candidate table - settings and scores together. The cell fill is the bar. */
const CAND_SORT_DEFAULT = "reward";

function paramColumns() {
  const keys = [];
  Object.values(st.catalog.search_space).forEach((sp) =>
    Object.keys(sp).forEach((k) => { if (!keys.includes(k)) keys.push(k); }));
  return keys.filter((k) => st.pool.some((c) => k in c.params));
}

function candColumns() {
  const T = st.catalog.tokens;
  const SHORT_PARAM = { perplexity: "perp", early_exaggeration: "exag",
                        n_neighbors: "nbrs", min_dist: "dist", MN_ratio: "MN" };
  const cols = paramColumns().map((k) => ({
    key: k, label: SHORT_PARAM[k] || k, full: k, kind: "param",
    get: (c) => (k in c.params ? c.params[k] : null),
    fmt: (v) => String(v),
  }));
  const f3s = (v) => f3(v).replace(/^0\./, ".");
  cols.push({ key: "reward", label: "R", full: "intent-weighted reward", kind: "score",
              get: (c) => c.reward, fmt: f3 });
  st.catalog.metrics.forEach((m) => cols.push({
    key: m, label: SHORT_METRIC[m] || m, full: T.metric_labels[m], kind: "metric",
    get: (c) => c.metrics[m], fmt: f3s,
  }));
  return cols;
}

function renderStrip() {
  const host = $("thumbs");
  if (!st.pool.length) { host.innerHTML = ""; renderCmpButton(); return; }

  const cols = candColumns();
  const sortKey = st.candSort || CAND_SORT_DEFAULT;
  const col = cols.find((x) => x.key === sortKey) || cols.find((x) => x.key === "reward");
  const dir = st.candDesc === false ? 1 : -1;
  const cs = st.pool.slice().sort((a, b) => {
    const va = col.get(a), vb = col.get(b);
    if (va == null) return 1;
    if (vb == null) return -1;
    return (va > vb ? 1 : va < vb ? -1 : 0) * dir;
  });

  /* Each column is scaled over the whole pool, so the fill is its rank there. */
  cols.forEach((cl) => {
    const vs = st.pool.map(cl.get).filter((v) => v != null && isFinite(+v)).map(Number);
    if (!vs.length) { cl.sc = null; return; }
    let lo = Math.min(...vs), hi = Math.max(...vs);
    if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
    cl.sc = (v) => 0.08 + 0.92 * (Number(v) - lo) / (hi - lo);
  });

  const b = bestCand(), bk = b && keyOf(b);
  const arrow = (k) => (k === sortKey ? (dir < 0 ? " ▾" : " ▴") : "");
  const group = '<colgroup><col class="c-m">' +
    cols.map((cl) => '<col class="c-' + cl.kind + '">').join("") + '<col class="c-pin"></colgroup>';
  const head = "<tr><th class=\"ct-m\">Method</th>" +
    cols.map((cl) => '<th class="ct-' + cl.kind + '" data-sort="' + esc(cl.key) + '" title="' +
      esc(cl.full || cl.label) + ' — click to sort">' + esc(cl.label) + arrow(cl.key) + "</th>").join("") +
    '<th class="ct-pin"></th></tr>';

  const body = cs.map((c) => {
    const k = keyOf(c);
    const mc = methodColor(c.method);
    const cls = [k === st.showing ? "now" : "", k === st.pred ? "pred" : ""].filter(Boolean).join(" ");
    const cells = cols.map((cl) => {
      const v = cl.get(c);
      if (v == null) return '<td class="fill none">·</td>';
      const w = cl.sc ? Math.max(0, Math.min(1, cl.sc(v))) : 0;
      const tint = cl.kind === "param" ? "var(--gridline)"
                 : cl.kind === "time" ? "rgba(137,135,129,.35)" : mc;
      const op = cl.kind === "param" ? 0.55 : (cl.kind === "score" ? 0.5 : 0.26);
      return '<td class="fill ' + cl.kind + '">' +
        '<i style="width:' + (100 * w).toFixed(1) + "%;background:" + tint +
        ";opacity:" + op + '"></i><span>' + esc(cl.fmt(v)) + "</span></td>";
    }).join("");
    const pinned = st.sel.includes(k);
    return '<tr class="' + cls + '" data-k="' + esc(k) + '" tabindex="0">' +
      '<td class="ct-m" title="' + esc(c.method.toUpperCase() + " " + PT(c.params)) + '">' +
      '<span class="dot" style="background:' + mc + '"></span>' +
      (k === bk ? '<b class="star" title="best score">★</b>' : "") +
      (k === st.pred ? '<b class="rl" title="RL prediction">RL</b>' : "") +
      esc(c.method.toUpperCase()) + "</td>" +
      cells +
      '<td class="ct-pin"><button class="pin' + (pinned ? " on" : "") +
      '" type="button" title="add to comparison">' + (pinned ? "✓" : "+") + "</button></td></tr>";
  }).join("");

  host.innerHTML = '<div class="ctwrap"><table class="ctable">' + group + "<thead>" + head +
    "</thead><tbody>" + body + "</tbody></table></div>";

  renderCmpButton();

  host.querySelectorAll("th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      const k = th.dataset.sort;
      if (st.candSort === k) st.candDesc = !(st.candDesc !== false);
      else { st.candSort = k; st.candDesc = true; }
      renderStrip();
    });
  });
  host.querySelectorAll("tbody tr").forEach((tr) => {
    const c = findCand(tr.dataset.k);
    const open = () => showConfig(c);
    tr.addEventListener("click", (e) => { if (!e.target.closest(".pin")) open(); });
    tr.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); }
    });
    tr.querySelector(".pin").addEventListener("click", (e) => {
      e.stopPropagation();
      toggleSelect(tr.dataset.k);
    });
  });
}

/** The policy's grid walk - click a chip to view that step. */
function renderTraj() {
  const el = $("traj");
  const on = st.trajectory.length > 1;
  el.hidden = !on;
  if (!on) return;
  el.innerHTML = '<span class="tlab">RL search path</span>' + st.trajectory.map((t, i) => {
    const vals = Object.values(t.params || {});
    return (i ? '<span class="arrow">→</span>' : "") +
      '<button class="tstep" type="button" data-i="' + i + '"><span class="tn">' + (i + 1) +
      "</span><b>" + esc(t.method.toUpperCase()) + "</b>" +
      (vals.length ? " " + esc(vals.join(", ")) : "") +
      ' <span>R=' + f3(t.reward) + "</span></button>";
  }).join("");
  el.querySelectorAll(".tstep").forEach((btn) => {
    btn.addEventListener("click", () => showConfig(st.trajectory[+btn.dataset.i]));
  });
}

/** How many configs are picked - the way into the compare overlay. */
function renderCmpButton() {
  const b = $("cmp-open");
  b.hidden = !st.pool.length;
  b.textContent = st.sel.length ? "Compare picked · " + st.sel.length : "Compare";
}


/** Tiny scatter on a fixed-size canvas. */
function drawThumb(cv, thumb, colors, radius) {
  const g = cv.getContext("2d");
  const W = cv.width, H = cv.height;
  g.clearRect(0, 0, W, H);
  const xs = thumb.x, ys = thumb.y;
  let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
  for (let i = 0; i < xs.length; i++) {
    if (xs[i] < x0) x0 = xs[i]; if (xs[i] > x1) x1 = xs[i];
    if (ys[i] < y0) y0 = ys[i]; if (ys[i] > y1) y1 = ys[i];
  }
  const pad = 6;
  const s = Math.min((W - 2 * pad) / (x1 - x0 || 1), (H - 2 * pad) / (y1 - y0 || 1));
  const ox = pad + ((W - 2 * pad) - s * (x1 - x0)) / 2;
  const oy = pad + ((H - 2 * pad) - s * (y1 - y0)) / 2;
  g.globalAlpha = 0.75;
  for (let i = 0; i < xs.length; i++) {
    g.fillStyle = colors[i];
    g.beginPath();
    g.arc(ox + s * (xs[i] - x0), H - oy - s * (ys[i] - y0), radius || 1.6, 0, 6.2832);
    g.fill();
  }
  g.globalAlpha = 1;
}

function toggleSelect(key) {
  const i = st.sel.indexOf(key);
  if (i >= 0) st.sel.splice(i, 1); else st.sel.unshift(key);
  renderStrip();
  renderCompareBody();
}

/** Drag a floating card by its handle. Once moved it keeps that spot across
 *  re-renders - the position the user chose wins. */
function makeDraggable(el, handle) {
  if (el._drag) return;
  el._drag = true;
  handle.addEventListener("pointerdown", (ev) => {
    if (ev.target.closest("button")) return;
    ev.preventDefault();
    const host = el.offsetParent || el.parentElement;
    const hb = host.getBoundingClientRect(), b = el.getBoundingClientRect();
    const ox = ev.clientX - b.left, oy = ev.clientY - b.top;
    /* Pointer capture is nice but must not be required: listen on window so a
       failed capture does not kill the whole drag. */
    try { handle.setPointerCapture(ev.pointerId); } catch (e) { /* capture unavailable */ }
    const move = (e) => {
      const x = Math.max(0, Math.min(e.clientX - hb.left - ox, hb.width - b.width));
      const y = Math.max(0, Math.min(e.clientY - hb.top - oy, hb.height - b.height));
      el.style.left = x + "px";
      el.style.top = y + "px";
      el.style.right = "auto";
    };
    const up = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", up);
      try { handle.releasePointerCapture(ev.pointerId); } catch (e) { /* already released */ }
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  });
}

/* ======================================================= data panels */
function renderD() {
  renderStrip();
  renderProfile();
  renderHist();
  renderCorr();
  /* A section with no values is hidden outright, not filled with a placeholder. */
  const hasProfile = !!profileSource();
  const hasClusters = !!(st.detail && (st.detail.clusters || []).length);
  $("sh-prof").hidden = !hasClusters;
  $("dprofile").hidden = !hasClusters;
  $("sh-hist").hidden = !hasProfile;
  $("dhist").hidden = !hasProfile;
  $("sh-corr").hidden = !hasProfile;
  $("dcorr").hidden = !hasProfile;
  $("sh-grid").hidden = !hasProfile;
  $("corrgrid").hidden = !hasProfile;
  $("ph-data").hidden = !hasProfile && !hasClusters;
  $("ph-cand").hidden = !st.pool.length;
  $("thumbs").hidden = !st.pool.length;
}

function selConfigs() {
  return st.sel.map(findCand).filter(Boolean);
}

/* ---- Cluster character: draw the direction and size of the shift ------- */
function renderProfile() {
  const host = $("dprofile");
  const cl = st.detail && st.detail.clusters;
  /* An empty section must not absorb the leftover height. */
  host.classList.toggle("waiting", !cl || !cl.length);
  if (!cl || !cl.length) { host.innerHTML = ""; return; }
  const T = st.catalog.tokens;
  const color = (i) => (i >= 0 && i < T.categorical.length ? T.categorical[i] : T.other);

  /* Splitting per cluster only shows "rank within C0". Put everything on one
     axis, mark the cluster with a dot, and let sorting pick what leads. */
  const rows = cl.flatMap((c) =>
    c.top_features.map((f) => ({ id: c.id, name: f.name, effect: f.effect })));
  const mode = st.profSort || "abs";
  const by = {
    abs: (x, y) => Math.abs(y.effect) - Math.abs(x.effect),
    high: (x, y) => y.effect - x.effect,
    low: (x, y) => x.effect - y.effect,
    name: (x, y) => x.name.localeCompare(y.name) || (x.id - y.id),
    cluster: (x, y) => (x.id - y.id) || (Math.abs(y.effect) - Math.abs(x.effect)),
  };
  rows.sort(by[mode] || by.abs);
  const top = rows.slice(0, 12);
  /* Scale over all rows: changing the sort must not change what a bar means. */
  const maxEff = Math.max(0.5, ...rows.map((r) => Math.abs(r.effect)));

  const legend = '<div class="cplegend">' + cl.map((c) =>
    '<span title="' + esc(c.size + " pts · " + pct(c.share) +
      (c.purity != null ? " · mostly " + c.dominant_label + " " + pct(c.purity) : "")) + '">' +
    '<i style="background:' + color(c.id) + '"></i>C' + c.id +
    (c.purity != null ? " mostly <b>" + esc(String(c.dominant_label)) + "</b>" : "") +
    "</span>").join("") + "</div>";

  const body = top.map((r) => {
    const w = (50 * Math.abs(r.effect) / maxEff).toFixed(1);
    const up = r.effect >= 0;
    return "<tr>" +
      '<td><span class="pp-n" title="' + esc(r.name) + ' · C' + r.id + '">' +
        '<i class="pp-c" style="background:' + color(r.id) + '"></i>' + esc(r.name) + "</span></td>" +
      '<td><span class="pp-bar"><u></u><i style="' + (up ? "left:50%;" : "right:50%;") +
        "width:" + w + "%;background:" + (up ? T.diverging.high : T.diverging.low) +
        '"></i></span></td>' +
      '<td class="pp-v ' + (up ? "up" : "dn") + '">' + (up ? "+" : "−") +
        f2(Math.abs(r.effect)) + "</td></tr>";
  }).join("");

  /* Click a header to sort by it - same gesture as the candidate table. */
  const mark = (m) => (mode === m ? " ▾" : "");
  host.innerHTML = legend +
    '<table class="ptable">' +
    '<colgroup><col class="p-n"><col class="p-b"><col class="p-v"></colgroup>' +
    '<thead><tr>' +
    '<th data-sort="' + (mode === "name" ? "cluster" : "name") + '" title="by variable name; click again for by cluster">' +
      "Variable" + mark("name") + (mode === "cluster" ? " ▾" : "") + "</th>" +
    '<th data-sort="abs" title="largest shift first">' +
      '<span class="pth-ax"><span>low</span><span class="pth-k">shift' + mark("abs") +
      "</span><span>high</span></span></th>" +
    '<th data-sort="' + (mode === "high" ? "low" : "high") + '" title="highest first; click again for lowest">' +
      "Value" + (mode === "high" ? " ▾" : mode === "low" ? " ▴" : "") + "</th>" +
    "</tr></thead><tbody>" + body + "</tbody></table>";

  host.querySelectorAll("th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      st.profSort = th.dataset.sort;
      $("prof-sort").value = st.profSort;
      renderProfile();
    });
  });
}

/* ---- Variable distribution: one variable, overlaid per cluster -------- */
/** After a run, grouped by the on-screen clusters; before it, by true label. */
function profileSource() {
  return st.detail || st.profile || null;
}

/** Colour and name of whatever the rows are grouped by. */
function groupColors() {
  const T = st.catalog.tokens;
  return (i) => (i >= 0 && i < T.categorical.length ? T.categorical[i] : T.other);
}
function groupName(i) {
  if (st.detail) return "C" + i;
  const labs = (st.profile && st.profile.group_labels) || [];
  return labs[i] != null ? String(labs[i]) : "G" + i;
}

function renderHist() {
  const host = $("dhist"), pick = $("feat-pick");
  const src = profileSource();
  const F = src && src.features;
  if (!F || !F.features.length) { host.innerHTML = ""; pick.innerHTML = ""; return; }
  /* Keep the choice across configs - seeing one variable in several pictures */
  const names = F.features.map((f) => f.name);
  if (pick.dataset.filled !== names.join("|")) {
    const prev = st.featName;
    pick.innerHTML = F.features.map((f) =>
      '<option value="' + esc(f.name) + '">' + esc(f.name) + "</option>").join("");
    pick.dataset.filled = names.join("|");
    pick.value = names.includes(prev) ? prev : names[0];
  }
  st.featName = pick.value;
  const f = F.features.find((x) => x.name === st.featName) || F.features[0];

  const color = groupColors();
  const W = 300, H = 92, padL = 4, padR = 4, padT = 6, padB = 16;
  const pw = W - padL - padR, ph = H - padT - padB;
  const nb = f.hist[0].length;
  const cmax = Math.max(1, ...f.hist.flat());
  const bw = pw / nb;

  let svg = '<svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none">';
  /* Overlay the clusters semi-transparently so the split is visible */
  f.hist.forEach((counts, ci) => {
    counts.forEach((v, b) => {
      if (!v) return;
      const h = ph * v / cmax;
      svg += '<rect x="' + (padL + b * bw).toFixed(2) + '" y="' + (padT + ph - h).toFixed(2) +
        '" width="' + Math.max(0.6, bw - 0.6).toFixed(2) + '" height="' + h.toFixed(2) +
        '" fill="' + color(F.clusters[ci]) + '" opacity="0.55"/>';
    });
  });
  /* per-cluster means */
  f.cluster_means.forEach((mv, ci) => {
    const x = padL + pw * (mv - f.lo) / ((f.hi - f.lo) || 1);
    svg += '<line x1="' + x.toFixed(2) + '" y1="' + padT + '" x2="' + x.toFixed(2) +
      '" y2="' + (padT + ph) + '" stroke="' + color(F.clusters[ci]) +
      '" stroke-width="1.5" stroke-dasharray="3 2"/>';
  });
  svg += '<line x1="' + padL + '" y1="' + (padT + ph) + '" x2="' + (W - padR) + '" y2="' +
    (padT + ph) + '" stroke="var(--axis)" stroke-width="1"/>';
  [[padL, f.lo, "start"], [W - padR, f.hi, "end"]].forEach(([x, v, anc]) => {
    svg += '<text x="' + x + '" y="' + (H - 4) + '" font-size="9" text-anchor="' + anc +
      '" fill="var(--text-muted)">' + f2(v) + "</text>";
  });
  svg += "</svg>";

  const means = f.cluster_means.map((mv, ci) =>
    '<span><i class="dot" style="background:' + color(F.clusters[ci]) + '"></i>' +
    esc(groupName(F.clusters[ci])) + " " + f2(mv) + "</span>").join("");
  host.innerHTML = svg + '<div class="hlegend">' + means + "</div>";
}

/* ---- Variable correlations: strongest pairs here, heatmap next door --- */
/** The heatmap, large - an overlay like 'Picked configs'. */
function showCorrOverlay() {
  const R = (profileSource() || {}).relations;
  if (!R || !R.m.length) return;
  st.overlay = "corr";
  $("overlay-title").textContent = "Variable correlations";
  $("overlay-sub").textContent = "red = rise together · blue = move opposite · " +
    Math.min(20, R.names.length) + " variables";
  $("overlay").hidden = false;
  $("overlay-body").innerHTML = '<div class="corrwrap" id="corr-overlay"></div>';
  renderCorrGrid($("corr-overlay"), R, true);
  $("overlay-body").scrollTop = 0;
}

function renderCorr() {
  const host = $("dcorr");
  const src = profileSource();
  const R = src && src.relations;
  const grid = $("corrgrid");
  if (!R || !R.pairs.length) { host.innerHTML = ""; grid.innerHTML = ""; return; }
  renderCorrGrid(grid, R, false);

  host.innerHTML = '<table class="crtable"><tbody>' + R.pairs.slice(0, 4).map((pr) => {
    const w = Math.abs(pr.r);
    const col = pr.r >= 0 ? "var(--diverging-high)" : "var(--diverging-low)";
    return "<tr><td class=\"cr-n\" title=\"" + esc(pr.a + " ~ " + pr.b) + '">' +
      esc(pr.a) + ' <span class="cr-t">~</span> ' + esc(pr.b) + "</td>" +
      '<td class="num"><span class="nv">' + (pr.r >= 0 ? "+" : "−") + f2(Math.abs(pr.r)) +
      '</span><span class="nb"><i style="width:' + (100 * w).toFixed(0) + "%;background:" +
      col + '"></i></span></td></tr>';
  }).join("") + "</tbody></table>";
}

/** The heatmap. `big` draws the overlay-sized version. */
function renderCorrGrid(host, R, big) {
  const N = Math.min(big ? 20 : 10, R.names.length);
  const names = R.names.slice(0, N);
  const longest = Math.max(...names.map((x) => x.length));
  const lab = big ? Math.max(110, 8 * longest + 12) : Math.min(150, Math.max(60, 5.2 * longest + 8));
  const cell = big ? 34 : 20;
  const W = lab + N * cell + 2, H = lab + N * cell + 2;
  const col = (v) => {
    const u = Math.min(1, Math.abs(v));
    return v >= 0 ? "rgba(227,73,72," + (0.07 + 0.83 * u).toFixed(2) + ")"
                  : "rgba(42,120,214," + (0.07 + 0.83 * u).toFixed(2) + ")";
  };
  const fs = big ? 12.5 : 9;
  let g = '<svg class="chgrid" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="Variable correlations"' +
    (big ? ' width="' + W + '" height="' + H + '"' : "") + ">";
  names.forEach((nm, i) => {
    g += '<text x="' + (lab - 4) + '" y="' + (lab + i * cell + cell / 2 + fs * 0.35) +
      '" font-size="' + fs + '" text-anchor="end" fill="var(--text-secondary)">' + esc(nm) + "</text>";
    g += '<text transform="translate(' + (lab + i * cell + cell / 2 + fs * 0.35) + "," + (lab - 4) +
      ') rotate(-90)" font-size="' + fs + '" text-anchor="start" fill="var(--text-secondary)">' +
      esc(nm) + "</text>";
  });
  for (let i = 0; i < N; i++) {
    for (let j = 0; j < N; j++) {
      const v = R.m[i][j];
      g += '<rect x="' + (lab + j * cell) + '" y="' + (lab + i * cell) + '" width="' + (cell - 1) +
        '" height="' + (cell - 1) + '" fill="' + col(v) + '"><title>' +
        esc(names[i] + " ~ " + names[j]) + ": " + v + "</title></rect>";
      if (big && i !== j) {
        g += '<text x="' + (lab + j * cell + cell / 2) + '" y="' + (lab + i * cell + cell / 2 + 4) +
          '" font-size="11" text-anchor="middle" fill="' +
          (Math.abs(v) > 0.6 ? "#fff" : "var(--text-secondary)") + '">' +
          (v >= 0 ? "" : "−") + f2(Math.abs(v)).replace("0.", ".") + "</text>";
      }
    }
  }
  g += "</svg>";
  host.innerHTML = g +
    '<p class="chnote"><span><i style="background:var(--diverging-high)"></i>rise together</span>' +
    '<span><i style="background:var(--diverging-low)"></i>opposite</span></p>';
}

/** Compare the picked configs - table, shared parameters, value spread. */
function showCompareOverlay() {
  const pset = new Set();
  Object.values(st.catalog.search_space).forEach((sp) => Object.keys(sp).forEach((k) => pset.add(k)));
  const params = Array.from(pset);
  const cur = st.cmpParam && params.includes(st.cmpParam) ? st.cmpParam : params[0];
  st.cmpParam = cur;

  $("overlay-title").textContent = "Picked configs";
  $("overlay-sub").textContent = st.sel.length + " picked · out of " + st.pool.length + " candidates";
  $("overlay").hidden = false;
  $("overlay-body").innerHTML =
    '<section><h2>Score by config</h2><div class="card" id="ov-d1"></div></section>' +
    '<section><h2>Shared parameter values</h2>' +
    '<p class="lede">Dots joined on one row are configs that share that value.</p>' +
    '<div class="card" id="ov-d2"></div></section>' +
    '<section><h2>Parameter value spread</h2>' +
    '<div class="controls"><label class="inline">parameter <select id="ov-d3p">' +
    params.map((k) => '<option value="' + esc(k) + '"' + (k === cur ? " selected" : "") +
      ">" + esc(k) + "</option>").join("") + "</select></label></div>" +
    '<div class="card" id="ov-d3"></div></section>';
  $("overlay-body").scrollTop = 0;
  $("ov-d3p").addEventListener("change", (e) => {
    st.cmpParam = e.target.value;
    renderD3($("ov-d3"), st.cmpParam);
  });
  renderCompareBody();
}

function renderCompareBody() {
  if (!$("ov-d1")) return;
  renderD1($("ov-d1"));
  renderD2($("ov-d2"));
  renderD3($("ov-d3"), st.cmpParam);
  $("overlay-sub").textContent = st.sel.length + " picked · out of " + st.pool.length + " candidates";
}



/** One column's scale: the observed range over the whole pool. Scaling only
 *  over the picked rows would always put the lowest at zero, reading as "worst". */
function colScale(get) {
  const vs = st.pool.map(get).filter((v) => v != null && isFinite(v));
  if (!vs.length) return null;
  let lo = Math.min(...vs), hi = Math.max(...vs);
  if (hi - lo < 1e-9) { lo -= 0.005; hi += 0.005; }
  return { lo: lo, hi: hi, at: (v) => 0.1 + 0.9 * (v - lo) / (hi - lo) };
}

/** One value as a number + bar cell. The leading zero is dropped to save width. */
function barCell(v, sc, color, digits) {
  if (v == null) return '<td class="num"><span class="nv">—</span></td>';
  const txt = (digits === 2 ? f2(v) : f3(v)).replace(/^0\./, ".");
  const w = sc ? Math.max(0, Math.min(1, sc.at(v))) : 0;
  return '<td class="num" title="' + f3(v) + '"><span class="nv">' + txt + "</span>" +
    '<span class="nb"><i style="width:' + (100 * w).toFixed(1) + "%;background:" + color +
    '"></i></span></td>';
}

function renderD1(host) {
  const cs = selConfigs();
  if (!cs.length) {
    host.innerHTML = '<p class="hint">Use ＋ in the candidate table to collect configs</p>';
    return;
  }
  const T = st.catalog.tokens;
  const b = bestCand();
  const hasQ = cs.some((c) => c.q != null);

  const cols = [{ key: "reward", label: "R", full: "intent-weighted reward R",
                  get: (c) => c.reward, digits: 3 }];
  st.catalog.metrics.forEach((m) => cols.push({
    key: m, label: shortMetric(m), full: T.metric_labels[m],
    get: (c) => c.metrics[m], digits: 3,
  }));
  if (hasQ) cols.push({ key: "q", label: "Pref", full: "policy preference V(s)",
                        get: (c) => c.q, digits: 2, red: true });
  cols.forEach((col) => { col.sc = colScale(col.get); });

  const head = "<tr><th class=\"h-cfg\">Config</th>" + cols.map((col) =>
    '<th title="' + esc(col.full) +
    (col.sc ? " · bar scale " + f2(col.sc.lo) + "–" + f2(col.sc.hi) : "") +
    '">' + esc(col.label) + "</th>").join("") + "</tr>";

  const body = cs.map((c) => {
    const k = keyOf(c);
    const isPred = k === st.pred, isBest = b && keyOf(b) === k;
    const mc = methodColor(c.method);
    return '<tr class="' + (isPred ? "pred" : "") + '" data-k="' + esc(k) + '">' +
      '<td class="c-cfg">' +
        '<div class="cfg-name"><span class="mchip"><span class="dot" style="background:' +
          mc + '"></span>' + esc(c.method.toUpperCase()) + "</span>" +
          (isPred ? '<span class="dbadge pred">RL</span>' : "") +
          (isBest ? '<span class="dbadge best">best</span>' : "") + "</div>" +
        '<div class="dparams" title="' + esc(PT(c.params)) + '">' + esc(PT(c.params)) + "</div>" +
        '<div class="dacts"><button data-act="show">Show large</button>' +
        '<button data-act="detail">Details</button>' +
        '<button data-act="drop">Remove</button></div>' +
      "</td>" +
      cols.map((col) => barCell(col.get(c), col.sc, col.red ? PRED_COLOR : mc, col.digits)).join("") +
      "</tr>";
  }).join("");

  host.innerHTML = '<table class="dtable"><thead>' + head + "</thead><tbody>" + body +
    "</tbody></table>" +
    '<p class="dtnote">bar = rank among ' + st.pool.length + " candidates</p>";

  host.querySelectorAll("tbody tr").forEach((row, i) => {
    const c = cs[i];
    row.querySelector('[data-act="show"]').addEventListener("click", () => showConfig(c));
    row.querySelector('[data-act="detail"]').addEventListener("click", () => showOverlay(c));
    row.querySelector('[data-act="drop"]').addEventListener("click", () => toggleSelect(keyOf(c)));
    row.querySelector('[data-act="show"]').addEventListener("click", () => { $("overlay").hidden = true; });
  });
}

/* Which (method, parameter value) tokens the picked configs share. */
function renderD2(host) {
  const cs = selConfigs();
  if (cs.length < 2) {
    host.innerHTML = '<p class="hint">Shown once two or more are picked</p>';
    return;
  }
  const tokens = [];
  const tokenOf = (label, color) => {
    let t = tokens.find((x) => x.label === label);
    if (!t) { t = { label: label, color: color, cols: new Set() }; tokens.push(t); }
    return t;
  };
  cs.forEach((c, j) => {
    tokenOf(c.method.toUpperCase(), methodColor(c.method)).cols.add(j);
    Object.keys(c.params).forEach((p) => {
      tokenOf(p + " = " + c.params[p], null).cols.add(j);
    });
  });

  const CW = 34;
  const head = "<tr><th></th>" + cs.map((c, j) => {
    const isPred = keyOf(c) === st.pred;
    return '<th' + (isPred ? ' class="pred"' : "") + ' title="' + esc(c.method + " " + PT(c.params)) +
      '"><canvas width="30" height="24" data-j="' + j + '"></canvas></th>';
  }).join("") + "</tr>";

  const body = tokens.map((t) => {
    const cols = Array.from(t.cols).sort((a, b) => a - b);
    const first = cols[0], last = cols[cols.length - 1];
    return '<tr><th class="rowh">' +
      (t.color ? '<span class="kdot" style="background:' + t.color + '"></span>' : "") +
      esc(t.label) + "</th>" +
      cs.map((c, j) => {
        const on = t.cols.has(j);
        let line = "";
        if (on && cols.length > 1 && j > first && j <= last) {
          line = '<span class="cline" style="left:-50%;width:100%"></span>';
        }
        return "<td>" + line + '<span class="cdot' + (on ? "" : " off") + '"></span></td>';
      }).join("") + "</tr>";
  }).join("");

  host.innerHTML = '<div class="d2wrap"><table class="d2" style="min-width:' +
    (140 + CW * cs.length) + 'px"><thead>' + head + "</thead><tbody>" + body + "</tbody></table></div>";

  host.querySelectorAll("thead canvas").forEach((cv) => {
    const c = cs[+cv.dataset.j];
    if (c.thumb) drawThumb(cv, c.thumb, thumbPalette(c));
  });
}

/* Distribution of one parameter over the candidate pool. */
function renderD3(host, pname) {
  if (!st.pool.length) { host.innerHTML = '<p class="hint">Shown after a run</p>'; return; }
  const grid = [];
  Object.entries(st.catalog.search_space).forEach(([m, sp]) => {
    if (sp[pname]) sp[pname].forEach((v) => { if (!grid.includes(v)) grid.push(v); });
  });
  grid.sort((a, b) => a - b);
  if (!grid.length) { host.innerHTML = '<p class="hint">No method uses this parameter</p>'; return; }

  const counts = grid.map(() => 0), selCounts = grid.map(() => 0);
  st.pool.forEach((c) => {
    if (!(pname in c.params)) return;
    const i = grid.findIndex((v) => String(v) === String(c.params[pname]));
    if (i < 0) return;
    counts[i]++;
    if (st.sel.includes(keyOf(c))) selCounts[i]++;
  });

  const W = 300, H = 110, bot = 22, left = 4;
  const cmax = Math.max(1, ...counts);
  const bw = (W - left * 2) / grid.length;
  let s = '<svg viewBox="0 0 ' + W + " " + H + '">';
  grid.forEach((v, i) => {
    const x = left + i * bw;
    const h = (H - bot - 14) * counts[i] / cmax;
    s += '<rect x="' + (x + 3) + '" y="' + (H - bot - h) + '" width="' + (bw - 6) +
         '" height="' + h + '" fill="var(--series-1)" opacity="0.5" rx="2"/>';
    if (selCounts[i]) {
      const hs = (H - bot - 14) * selCounts[i] / cmax;
      s += '<rect x="' + (x + 3) + '" y="' + (H - bot - hs) + '" width="' + (bw - 6) +
           '" height="' + hs + '" fill="var(--text-primary)" opacity="0.9" rx="2"/>';
    }
    if (counts[i]) {
      s += '<text x="' + (x + bw / 2) + '" y="' + (H - bot - h - 4) +
           '" font-size="9.5" text-anchor="middle" fill="var(--text-secondary)">' + counts[i] + "</text>";
    }
    s += '<text x="' + (x + bw / 2) + '" y="' + (H - 8) +
         '" font-size="9.5" text-anchor="middle" fill="var(--text-muted)">' + v + "</text>";
  });
  s += '<line x1="' + left + '" y1="' + (H - bot) + '" x2="' + (W - left) + '" y2="' + (H - bot) +
       '" stroke="var(--axis)" stroke-width="1"/></svg>';
  host.innerHTML = s;
}

/* ------------------------------------------------------- detail overlay */
async function showOverlay(cfg) {
  const c = findCand(keyOf(cfg)) || cfg;
  const k = keyOf(c);
  setMsg("Explaining clusters…");
  try {
    if (!st.details[k]) {
      st.details[k] = await api("/api/explain", {
        session_id: st.sessionId, method: c.method, params: c.params,
      });
    }
    const D = Object.assign(payloadD(), st.details[k]);
    $("overlay-title").textContent = c.method.toUpperCase() + " · " + PT(c.params);
    $("overlay-sub").textContent = "Click a candidate thumbnail to switch to it";
    /* unhide BEFORE rendering - a display:none canvas measures 0x0 */
    $("overlay").hidden = false;
    DimTuneViz.render($("overlay-body"), D);
    $("overlay-body").scrollTop = 0;
    setMsg("");
  } catch (e) {
    setMsg(e.message, true);
  }
}

/* ---------------------------------------------------------------- render */
function renderAll() {
  $("advE").classList.toggle("locked", !st.sessionId);
  renderCenter();
  renderD();
}

boot().catch((e) => setMsg("Startup failed · " + e.message, true));
})();
