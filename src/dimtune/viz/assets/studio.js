/* DimTune 스튜디오 — four-zone control logic.
 *
 *   A 모델 입력   dataset + 자연어 의도(→ 가중치 w) + 비교 범위, [분석 실행]
 *   B 결과        the selected config's embedding, LARGE (cluster colours,
 *                 hover, box-select zoom, 기본/핵심–주변 views), with the
 *                 candidate filmstrip underneath — clicking a thumbnail swaps
 *                 the big picture. The trained CQL policy's prediction is
 *                 framed red; its grid walk is a numbered chip row.
 *   C 설정 평가   per-metric distributions over the candidate pool, brushable
 *                 — a brushed range dims non-matching thumbnails.
 *   D 로컬 탐색   D1 pinned-config cards (+ policy preference), D2 the
 *                 config-keyword matrix, D3 a parameter histogram.
 *
 * Server round trips: /api/session, /intent, /api/candidates, /api/evaluate
 * per config, /api/policy for the RL prediction, /api/explain per shown
 * config (memoized). Weight sliders rescore in the browser with the same
 * formula the server uses (DimTuneViz.reward), then re-ask the policy once,
 * debounced.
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

// Short label on the chip, full sentence into the input — the chip has to be
// scannable in a 240px column, the prompt has to read like something a user
// would type.
const EXAMPLES = [
  { k: "군집 분리", t: "군집이 잘 나뉘어 보이게 해줘" },
  { k: "전역 거리", t: "전체적인 거리 관계를 유지해줘" },
  { k: "이웃 세밀", t: "이웃 관계를 세밀하게 보고 싶어" },
  { k: "왜곡 적게", t: "왜곡 없이 신뢰할 수 있게" },
];

const PRED_COLOR = "#e34948";

/* Plain-language glosses for a non-expert. The metric ones say what the
   metric looks at; the parameter ones state the usual tendency only ("~하는
   편") — the effect is data-dependent and the UI must not promise more. */
const MET_PHRASE = {
  trustworthiness: "가까운 점끼리의 관계",
  continuity: "원래 이웃이 남는지",
  knn_accuracy: "같은 라벨끼리 모이는지",
  distance_correlation: "멀고 가까운 전체 배치",
};
const MET_SHORT = {
  trustworthiness: "신뢰도", continuity: "연속성",
  knn_accuracy: "kNN 정확도", distance_correlation: "거리 상관",
};
const PARAM_HINT = {
  n_neighbors: "크게 하면 더 넓은 범위의 이웃을 반영하는 편",
  min_dist: "크게 하면 점이 덜 뭉치는 편",
  perplexity: "크게 하면 더 넓은 범위의 이웃을 반영하는 편",
  early_exaggeration: "크게 하면 초반에 덩어리 사이를 더 벌리는 편",
};

const st = {
  catalog: null,
  source: "builtin",
  sessionId: null,
  dataset: null,
  intentText: "",
  weights: {},          // live weights (slider-editable)
  intentWeights: {},    // what the intent sentence produced
  pool: [],             // every evaluated config {method, params, metrics, reward, thumb, q?, visited?}
  showing: null,        // keyOf the config drawn large in B
  detail: null,         // /api/explain payload for the shown config
  pred: null,           // the RL policy's predicted config key, or null
  trajectory: [],       // the policy's grid walk [{method, params, reward}]
  sel: [],              // D-panel pins, ordered list of keys
  filters: {},          // axis key -> [lo, hi] or undefined
  details: {},          // keyOf -> /api/explain result (memoized per session run)
  view: "main",         // which figure is on screen: main | core
  policyOn: false,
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
  $("run").textContent = on ? (label || "실행 중…") : "분석 실행";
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

/* Metric axes shown in C. */
function axes() {
  // The C panel is a 2-column grid in a 300px rail: labels have to stay on one
  // line, so the English gloss the report carries is dropped here.
  const short = (t) => t.replace(/\s*[(（].*$/, "");
  return [{ key: "reward", label: "보상 R" }].concat(
    st.catalog.metrics.map((m) => ({ key: m, label: short(st.catalog.tokens.metric_labels[m]) })));
}
function axisValue(c, key) { return key === "reward" ? c.reward : c.metrics[key]; }

function passesFilters(c) {
  for (const key in st.filters) {
    const r = st.filters[key];
    if (!r) continue;
    const v = axisValue(c, key);
    if (v == null) continue;                 // unlabeled data: no knn — never hide everything
    if (v < r[0] || v > r[1]) return false;
  }
  return true;
}

/* ---------------------------------------------------------------- boot(A) */
async function boot() {
  st.catalog = await api("/api/catalog");
  st.policyOn = st.catalog.policy_available;
  st.intentWeights = uniformWeights();
  st.weights = Object.assign({}, st.intentWeights);

  const sel = $("ds-select");
  const g1 = document.createElement("optgroup"); g1.label = "sklearn 내장 (즉시 사용)";
  st.catalog.builtin.forEach((n) => g1.appendChild(new Option(n, n)));
  const g2 = document.createElement("optgroup"); g2.label = "OpenML 카탈로그 (첫 실행 시 다운로드)";
  st.catalog.openml.forEach((d) => g2.appendChild(new Option(d.name + "  ·  " + d.domain + "  ·  " + d.shape, d.name)));
  sel.append(g1, g2);
  sel.value = "wine";
  sel.addEventListener("change", () => { st.sessionId = null; updateHints(); });
  $("csv").addEventListener("change", () => { st.sessionId = null; });
  $("label-col").addEventListener("change", () => { st.sessionId = null; });

  $("intent-examples").innerHTML = EXAMPLES.map((e) =>
    '<button type="button" data-t="' + esc(e.t) + '" title="' + esc(e.t) + '">' +
    esc(e.k) + "</button>").join("");
  $("intent-examples").addEventListener("click", (e) => {
    if (e.target.dataset.t) $("intent").value = e.target.dataset.t;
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
  }));

  $("run").addEventListener("click", run);
  $("reset-w").addEventListener("click", () => {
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

  /* D: 결과 해석 (LLM 자리) */
  $("interp-run").addEventListener("click", runInterpret);

  /* C */
  $("c-reset").addEventListener("click", () => { st.filters = {}; renderAll(); });

  /* D */
  $("d1-clear").addEventListener("click", () => { st.sel = []; renderD(); renderStrip(); });
  const pset = new Set();
  Object.values(st.catalog.search_space).forEach((sp) => Object.keys(sp).forEach((k) => pset.add(k)));
  $("d3-param").innerHTML = Array.from(pset).map((p) =>
    '<option value="' + p + '">' + p + "</option>").join("");
  $("d3-param").addEventListener("change", renderD3);

  /* overlay */
  $("overlay-close").addEventListener("click", () => { $("overlay").hidden = true; });
  $("overlay").addEventListener("click", (e) => { if (e.target === $("overlay")) $("overlay").hidden = true; });
  $("overlay-body").addEventListener("dimtune:select", (e) => showOverlay(e.detail));

  updateHints();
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
  // The only number worth showing up front is how much work the run is:
  // it rides on the button that starts it, not in a paragraph beside it.
  const n = selectedMethods().length * (+$("per-method").value);
  $("run-count").textContent = n ? "· " + n + "개" : "";
}

/* ---------------------------------------------------------------- the run */
async function ensureSession() {
  if (st.sessionId) return;
  const fd = new FormData();
  if (st.source === "upload") {
    const f = $("csv").files[0];
    if (!f) throw new Error("CSV 파일을 선택하세요.");
    fd.append("file", f);
    fd.append("label_column", $("label-col").value.trim());
  } else {
    fd.append("dataset", $("ds-select").value);
  }
  setMsg("데이터 불러오는 중…");
  const res = await api("/api/session", fd, true);
  st.sessionId = res.session_id;
  st.dataset = res.dataset;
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
  busy(true, "실행 중…");
  setMsg("");
  try {
    await ensureSession();

    st.intentText = $("intent").value.trim();
    st.intentWeights = st.intentText
      ? (await api("/intent", { text: st.intentText })).weights
      : uniformWeights();
    st.weights = Object.assign({}, st.intentWeights);
    renderSliders();

    const methods = selectedMethods();
    if (!methods.length) throw new Error("비교할 기법을 하나 이상 선택하세요.");
    const { configs } = await api("/api/candidates",
      { methods: methods, per_method: +$("per-method").value });

    st.pool = []; st.pred = null; st.trajectory = []; st.sel = [];
    st.filters = {}; st.details = {}; st.detail = null; st.showing = null;
    DimTuneViz.clearSelection();
    st.interp = null;
    for (let i = 0; i < configs.length; i++) {
      setProgress(i, configs.length, configs[i].method.toUpperCase() + " 평가 중");
      await ensureCandidate(configs[i].method, configs[i].params);
    }

    if (st.policyOn && $("use-policy").checked) {
      setProgress(configs.length, configs.length, "RL 정책이 예측 중");
      await refreshPolicy();
    }

    /* Local exploration starts from what the system proposes: the RL
       prediction (if any), the reward argmax, and enough runners-up that the
       tray opens with something to compare — D2's shared-parameter matrix
       needs two configs before it says anything, and a panel that is empty on
       every first run reads as broken rather than ready. */
    st.sel = [];
    if (st.pred) st.sel.push(st.pred);
    const b = bestCand();
    if (b && !st.sel.includes(keyOf(b))) st.sel.push(keyOf(b));
    for (const c of st.pool.slice().sort((x, y) => y.reward - x.reward)) {
      if (st.sel.length >= 3) break;
      if (!st.sel.includes(keyOf(c))) st.sel.push(keyOf(c));
    }

    setProgress(configs.length, configs.length, "군집 설명 계산 중");
    await showConfig(findCand(st.pred) || b, true);

    setProgress(null);
    renderAll();
    setMsg(st.pred ? "완료 · RL 예측 표시됨" : "완료");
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

/* Debounced policy refresh after weight edits — the prediction is a function
   of w, so it must follow the sliders, but not on every input event. */
let policyTimer = null;
function schedulePolicyRefresh() {
  if (!(st.policyOn && $("use-policy").checked && st.sessionId && st.pool.length)) return;
  clearTimeout(policyTimer);
  policyTimer = setTimeout(async () => {
    try {
      const prevPred = st.pred;
      setMsg("RL 예측 재계산 중…");
      await refreshPolicy();
      if (st.pred && !st.sel.includes(st.pred)) {
        st.sel = [st.pred].concat(st.sel.filter((k) => k !== prevPred));
      }
      renderAll();
      setMsg("RL 예측 갱신됨");
    } catch (e) {
      setMsg("RL 예측 갱신 실패: " + e.message, true);
    }
  }, 700);
}

/* --------------------------------------------------- weights & expert(A) */
function rescore() {
  st.pool.forEach((c) => { c.reward = DimTuneViz.reward(c.metrics, st.weights); });
  queueRender();
  schedulePolicyRefresh();
}

/* A slider drag fires dozens of input events; repainting the big scatter on
   each one would stutter. Coalesce to one repaint per frame, with a timer
   escape hatch for throttled background tabs. */
let renderQueued = false;
function queueRender() {
  if (renderQueued) return;
  renderQueued = true;
  const go = () => { if (!renderQueued) return; renderQueued = false; renderAll(); };
  requestAnimationFrame(go);
  setTimeout(go, 120);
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
    $("sliders").querySelectorAll("[data-o]").forEach((o) => {
      o.textContent = pct(st.weights[o.dataset.o]);
    });
    rescore();
  };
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
    : '<p class="hint">조절할 파라미터 없음</p>';
}

async function runExpert() {
  if (st.busy) return;
  if (!st.sessionId) { setMsg("먼저 분석 실행", true); return; }
  busy(true, "평가 중…");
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
    setMsg("추가 후 전환됨");
  } catch (e) {
    setMsg(e.message, true);
  } finally {
    busy(false);
  }
}

/* ================================================ B: figure + filmstrip */
async function showConfig(cfg, quiet) {
  if (!cfg) return;
  const c = findCand(keyOf(cfg)) || await ensureCandidate(cfg.method, cfg.params);
  const k = keyOf(c);
  if (!quiet) setMsg("군집 설명 계산 중…");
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
    weights_note: "왼쪽 A 패널의 슬라이더로 바꿀 수 있습니다. 합은 항상 1로 정규화됩니다.",
    _tokens: st.catalog.tokens,
  }, st.detail);
}

function renderCenter() {
  const has = !!(st.detail && st.pool.length);
  $("empty").hidden = has;
  $("figbox").hidden = !has;
  $("strip").hidden = !has;
  if (!has) return;

  const D = payloadD();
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
  renderRecbar();
  renderStrip();
  renderTraj();
  renderLegend();
}

/** The figure caption changes with the view — it is what makes the plot readable. */
function updateCaption() {
  if (!st.detail) return;
  const q = st.detail.clusters_quality || {}, cur = st.detail.showing;
  const isPred = st.showing === st.pred;
  const head = "<b>" + esc(cur.method.toUpperCase()) + "</b> · " + esc(PT(cur.params)) +
    (isPred ? ' · <b style="color:' + PRED_COLOR + '">RL 정책이 예측한 설정</b>' : "") +
    " · ";
  $("fig-cap").innerHTML = head + (st.view === "core"
    ? "평균 핵심도 " + f2(q.mean_core) + " · 주변부 기준 " + f2(DimTuneViz.getCoreCut())
    : "k=" + q.k + " · 실루엣 " + f2(q.silhouette) + " · 이웃 보존 " + f2(q.mean_reliability) +
      (q.ari != null ? " · ARI " + f2(q.ari) : ""));
}

/* ------------------------------------------- B additions (11.28 구상안) */
/** What the system proposes right now: the RL prediction, else the R argmax. */
function recCand() {
  return (st.pred && findCand(st.pred)) || bestCand();
}

/** ③ One plain-language line under the figure: what the intent emphasised,
 *  where this picture stands, and how far to trust it. */
function renderExplain() {
  const el = $("explain");
  const cur = findCand(st.showing);
  if (!cur || !st.detail) { el.innerHTML = ""; return; }
  const ms = st.catalog.metrics;
  const top = ms.slice().sort((a, b) => (st.weights[b] || 0) - (st.weights[a] || 0))[0];
  const uniform = ms.every((m) => Math.abs((st.weights[m] || 0) - 1 / ms.length) < 1e-6);
  const head = uniform
    ? "의도 입력 없음 → 지표 4개를 같은 비중으로 봄"
    : (st.intentText ? "의도 &ldquo;" + esc(st.intentText) + "&rdquo; → " : "직접 조절한 비중 → ") +
      "가장 크게 본 것: <b>" + MET_PHRASE[top] + "</b> (" + pct(st.weights[top] || 0) + ")";

  const rec = recCand();
  const ranked = st.pool.slice().sort((a, b) => b.reward - a.reward);
  const rank = ranked.findIndex((c) => keyOf(c) === st.showing) + 1;
  let where;
  if (rec && keyOf(rec) === st.showing) {
    where = (st.showing === st.pred ? "RL 정책이 추천한 설정" : "지금 비중 기준 점수 1등") +
      " · 후보 " + st.pool.length + "개 중 " + rank + "등";
  } else if (rec) {
    const d = ms.filter((m) => cur.metrics[m] != null && rec.metrics[m] != null)
      .map((m) => [m, cur.metrics[m] - rec.metrics[m]])
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1])).slice(0, 2);
    where = "점수 " + f3(cur.reward) + " (추천 " + f3(rec.reward) + ") · 추천보다 " + d.map(([m, v]) =>
      MET_SHORT[m] + " " + (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3)).join(", ");
  } else where = "";

  const q = st.detail.clusters_quality || {};
  const lost = q.low_reliability_share;
  const trust = lost == null ? "" :
    "원래 이웃을 절반 넘게 잃은 점 " + pct(lost) +
    (lost > 0.25 ? " — 덩어리 사이 거리는 해석 주의 (색: 이웃 보존율)" : "");
  el.innerHTML = '<span class="ex-l1">' + head + (where ? " · " + where : "") + "</span>" +
    (trust ? '<span class="ex-l2">' + trust + "</span>" : "");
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
  const head = '<div class="pb-head"><b>파라미터 조절</b><span class="mchip"><span class="dot" style="background:' +
    methodColor(cur.method) + '"></span>' + esc(cur.method.toUpperCase()) + "</span>" +
    '<span class="pb-note">' + (keys.length
      ? "손을 떼면 그 설정으로 다시 그림 · 칸은 미리 정한 값"
      : "PCA는 조절할 파라미터가 없음 — 아래 후보에서 다른 기법을 고르면 나타남") + "</span></div>";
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
  busy(true, "계산 중…");
  setMsg("설정 계산 중…");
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
  const bits = ["<b>선택 " + idx.length.toLocaleString() + "점</b>"];
  if (S.label) bits.push("라벨 " + share(idx.map((i) => S.label[i])).map(([v, r]) => esc(v) + " " + pct(r)).join(" · "));
  bits.push("그림 위 덩어리 " + share(idx.map((i) => S.cluster[i])).map(([v, r]) => "C" + v + " " + pct(r)).join(" · "));
  bits.push("평균 이웃 보존율 " + f2(rel));
  bar.hidden = false;
  bar.innerHTML = "<span>" + bits.join(" &nbsp;·&nbsp; ") +
    ' <span class="sb-note">설정을 바꿔도 같은 점 표시</span></span>' +
    '<button type="button" id="sel-clear">선택 해제</button>';
  $("sel-clear").onclick = () => { DimTuneViz.clearSelection(); bar.hidden = true; };
}

/** ④ Click a blob (colour = 군집) → a small card built from the cluster
 *  explanation the server already computed for this picture. */
function showClusterCard(hit) {
  const card = $("ccard");
  if (!hit || DimTuneViz.getMode() !== "cluster" || !st.detail) { card.hidden = true; return; }
  const c = (st.detail.clusters || []).find((x) => x.id === hit.id);
  if (!c) { card.hidden = true; return; }
  const T = st.catalog.tokens;
  const col = hit.id >= 0 && hit.id < T.categorical.length ? T.categorical[hit.id] : T.other;
  const feats = c.top_features.slice(0, 3).map((f) =>
    "<li><b>" + esc(f.name) + "</b> 평균보다 " + Math.abs(f.effect).toFixed(2) + " 표준편차 " +
    (f.effect >= 0 ? "높음" : "낮음") + "</li>").join("");
  card.innerHTML =
    '<div class="cc-head"><span class="dot" style="background:' + col + '"></span><b>그림 위 덩어리 C' + c.id +
    '</b><button type="button" class="cc-x" aria-label="닫기">✕</button></div>' +
    '<div class="cc-meta">' + c.size.toLocaleString() + "점 (" + pct(c.share) + ")" +
    (c.purity != null ? " · 주 라벨 " + esc(c.dominant_label) + " " + pct(c.purity) : "") +
    " · 이웃 보존율 " + pct(c.reliability) + "</div>" +
    '<div class="cc-sub">이 덩어리를 만드는 변수</div><ul>' + feats + "</ul>" +
    '<div class="cc-foot">이 그림 위에서 나눈 덩어리 — 설정을 바꾸면 달라짐' +
    ' <button type="button" class="link cc-more">전체 군집 설명</button></div>';
  card.hidden = false;
  st.ccardKey = st.showing;
  card.querySelector(".cc-x").onclick = () => { card.hidden = true; };
  card.querySelector(".cc-more").onclick = () => { const k = findCand(st.showing); if (k) showOverlay(k); };
}

/** 결과 해석: only values the system already computed go to the server; an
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
    intent: uniform ? null : (st.intentText || "직접 조절한 비중"),
    top_metric: uniform ? null : { metric: top, phrase: MET_PHRASE[top], weight: st.weights[top] || 0 },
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
  $("interp").innerHTML = '<p class="hint">해석 만드는 중…</p>';
  try {
    const r = await api("/api/interpret", { facts: interpFacts() });
    if (st.showing !== key) return;
    st.interp = { key: key, r: r };
    renderInterp();
  } catch (e) {
    $("interp").innerHTML = '<p class="hint">' + esc(e.message) + "</p>";
  }
}

function renderInterp() {
  const el = $("interp");
  $("interp-run").disabled = !st.detail;
  if (!st.detail) return;
  if (!st.interp || st.interp.key !== st.showing) {
    el.innerHTML = '<p class="hint">지금 보는 그림(' + esc((findCand(st.showing) || {}).method || "").toUpperCase() +
      ")을 <b>해석 만들기</b>로 문장 정리</p>";
    return;
  }
  const r = st.interp.r;
  el.innerHTML = '<ul class="interp-lines">' + r.lines.map((l) => "<li>" + esc(l) + "</li>").join("") + "</ul>" +
    '<p class="interp-src">' + (r.source === "template"
      ? "LLM 연결 전 — 계산된 값으로 만든 문장. LLM을 연결하면 같은 근거 값으로 문장 작성"
      : "LLM이 계산된 값만 근거로 작성") + "</p>" +
    '<details class="interp-prompt"><summary>LLM에 보낼 근거 값</summary><pre>' + esc(r.prompt) + "</pre></details>";
}

/** Nudge, never auto-jump: if the recommendation moved away from what the
 *  user is looking at, say so and let them decide. */
function renderRecbar() {
  const bar = $("recbar");
  const p = st.pred && findCand(st.pred);
  const b = bestCand();
  let target = null, label = "";
  if (p && st.showing !== st.pred) {
    target = p;
    label = 'RL 정책의 예측은 <b style="color:' + PRED_COLOR + '">' + esc(p.method.toUpperCase()) +
      " " + esc(PT(p.params)) + "</b> (R=" + f3(p.reward) + ") 입니다.";
  } else if (!p && b && st.showing !== keyOf(b)) {
    target = b;
    label = "지금 가중치 기준 보상 최대는 <b>" + esc(b.method.toUpperCase()) +
      " " + esc(PT(b.params)) + "</b> (R=" + f3(b.reward) + ") 입니다.";
  }
  if (!target) { bar.hidden = true; return; }
  bar.hidden = false;
  bar.innerHTML = "<span>" + label + "</span>" +
    '<button type="button" id="jump">그 설정 보기</button>';
  $("jump").onclick = () => showConfig(target);
}

function renderStrip() {
  const host = $("thumbs");
  if (!st.pool.length) { host.innerHTML = ""; return; }
  const b = bestCand(), bk = b && keyOf(b);
  const cs = st.pool.slice().sort((x, y) => y.reward - x.reward);

  host.innerHTML = cs.map((c) => {
    const k = keyOf(c);
    const cls = ["scell",
      k === st.showing ? "showing" : "",
      k === st.pred ? "pred" : "",
      passesFilters(c) ? "" : "dim"].filter(Boolean).join(" ");
    const badges =
      (k === st.pred ? '<span class="nbadge pred">RL 예측</span>' : "") +
      (k === bk ? '<span class="nbadge best">R 최대</span>' : "");
    const pinned = st.sel.includes(k);
    return '<div class="' + cls + '" data-k="' + esc(k) + '" role="button" tabindex="0">' +
      (badges ? '<span class="sbadges">' + badges + "</span>" : "") +
      '<button class="pin' + (pinned ? " on" : "") + '" type="button" title="로컬 탐색(D)에 담기">' +
      (pinned ? "담김" : "＋담기") + "</button>" +
      '<canvas width="132" height="96" style="border-color:' + methodColor(c.method) + '"></canvas>' +
      '<div class="slab">' + esc(c.method.toUpperCase()) +
      ' <span class="sr">R=' + f3(c.reward) + "</span>" +
      "<small>" + esc(PT(c.params)) + "</small></div></div>";
  }).join("");

  host.querySelectorAll(".scell").forEach((cell) => {
    const c = findCand(cell.dataset.k);
    if (c && c.thumb) drawThumb(cell.querySelector("canvas"), c.thumb, thumbPalette(c));
    const open = () => showConfig(c);
    cell.addEventListener("click", open);
    cell.addEventListener("keydown", (e) => {
      if (e.key === "Enter" || e.key === " ") { e.preventDefault(); open(); }
    });
    cell.querySelector(".pin").addEventListener("click", (e) => {
      e.stopPropagation();
      toggleSelect(cell.dataset.k);
    });
  });
}

/** The policy's grid walk as a numbered chip row — click a step to view it. */
function renderTraj() {
  const el = $("traj");
  const on = st.trajectory.length > 1;
  el.hidden = !on;
  if (!on) return;
  el.innerHTML = '<span class="tlab">RL 탐색 경로</span>' + st.trajectory.map((t, i) => {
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

function renderLegend() {
  const bits = Object.keys(st.catalog.search_space).map((m) =>
    '<span><i class="dot" style="background:' + methodColor(m) + '"></i>' + m.toUpperCase() + "</span>");
  if (st.pred) bits.push('<span><i class="frame"></i>RL 예측</span>');
  $("b-legend").innerHTML = bits.join("");
}

/** Tiny scatter thumbnail on a fixed-size canvas. */
function drawThumb(cv, thumb, colors) {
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
    g.arc(ox + s * (xs[i] - x0), H - oy - s * (ys[i] - y0), 1.6, 0, 6.2832);
    g.fill();
  }
  g.globalAlpha = 1;
}

function toggleSelect(key) {
  const i = st.sel.indexOf(key);
  if (i >= 0) st.sel.splice(i, 1); else st.sel.unshift(key);
  renderD();
  renderStrip();
}

/* ========================================================= C: evaluation */
const BINS = 22;

function renderC() {
  const host = $("c-axes");
  if (!st.pool.length) {
    host.innerHTML = '<p class="hint">드래그하면 그 범위만 남습니다</p>';
    $("c-reset").hidden = true;
    return;
  }
  $("c-reset").hidden = !Object.values(st.filters).some(Boolean);
  const nPass = st.pool.filter(passesFilters).length;

  host.innerHTML = axes().map((a) => {
    const r = st.filters[a.key];
    return '<div class="caxis" data-axis="' + a.key + '">' +
      '<div class="cx-head"><span>' + esc(a.label) + "</span>" +
      (r ? '<span class="range">' + f2(r[0]) + "–" + f2(r[1]) + "</span>" : "") +
      (a.key === "reward" ? '<span class="nsel">' + nPass + "/" + st.pool.length + "개 통과</span>" : "") +
      "</div>" +
      '<div class="cx-plot"><svg></svg><div class="brushband"></div></div></div>';
  }).join("");

  host.querySelectorAll(".caxis").forEach((el) => {
    const key = el.dataset.axis;
    const vals = st.pool.map((c) => axisValue(c, key)).filter((v) => v != null);
    const svg = el.querySelector("svg");
    if (!vals.length) { svg.outerHTML = '<p class="hint">레이블이 없어 계산되지 않았습니다.</p>'; return; }
    drawHist(svg, el, key, vals);
  });
}

function drawHist(svg, el, key, vals) {
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi - lo < 1e-9) { lo -= 0.01; hi += 0.01; }
  const pad = (hi - lo) * 0.04; lo -= pad; hi += pad;
  const counts = new Array(BINS).fill(0);
  const selCounts = new Array(BINS).fill(0);
  st.pool.forEach((c) => {
    const v = axisValue(c, key);
    if (v == null) return;
    const b = Math.min(BINS - 1, Math.floor((v - lo) / (hi - lo) * BINS));
    counts[b]++;
    if (st.sel.includes(keyOf(c))) selCounts[b]++;
  });
  /* Draw at the container's real pixel size. The viewBox used to be a fixed
     260x52 stretched with preserveAspectRatio="none", which distorts every
     glyph the moment the panel is taller or narrower than that ratio — and
     the axis labels below are glyphs. Measuring first keeps the scale 1:1. */
  const plot = el.querySelector(".cx-plot");
  const box = plot.getBoundingClientRect();
  const W = Math.max(140, Math.round(box.width));
  const H = Math.max(34, Math.round(box.height));
  const padL = 19, padR = 4, padT = 5, padB = 13;   /* gutters for the ticks */
  const pw = W - padL - padR, phh = H - padT - padB;
  const cmax = Math.max(1, ...counts);
  const bw = pw / BINS;
  const r = st.filters[key];
  const base = padT + phh;
  let s = '<svg viewBox="0 0 ' + W + " " + H + '" preserveAspectRatio="none">';

  /* count gridlines — the y scale is "몇 개" and it should be readable */
  const yTicks = cmax >= 4 ? [cmax, Math.round(cmax / 2)] : [cmax];
  yTicks.forEach((t) => {
    const y = base - phh * t / cmax;
    s += '<line x1="' + padL + '" y1="' + y + '" x2="' + (W - padR) + '" y2="' + y +
         '" stroke="var(--gridline)" stroke-width="1" stroke-dasharray="2 3"/>';
    s += '<text x="' + (padL - 3) + '" y="' + (y + 3) + '" font-size="8" text-anchor="end" ' +
         'fill="var(--text-muted)">' + t + "</text>";
  });

  for (let b = 0; b < BINS; b++) {
    const x = padL + b * bw, v0 = lo + (hi - lo) * b / BINS, v1 = lo + (hi - lo) * (b + 1) / BINS;
    const inR = !r || (v1 >= r[0] && v0 <= r[1]);
    const h = phh * counts[b] / cmax;
    s += '<rect x="' + (x + 0.5) + '" y="' + (base - h) + '" width="' + (bw - 1) +
         '" height="' + h + '" fill="' + (inR ? "var(--series-1)" : "var(--gridline)") +
         '" opacity="' + (inR ? 0.55 : 0.9) + '"/>';
    if (selCounts[b]) {
      const hs = phh * selCounts[b] / cmax;
      s += '<rect x="' + (x + 0.5) + '" y="' + (base - hs) + '" width="' + (bw - 1) +
           '" height="' + hs + '" fill="var(--text-primary)" opacity="0.85"/>';
    }
  }

  /* axes: baseline + a tick every quarter of the value range */
  s += '<line x1="' + padL + '" y1="' + base + '" x2="' + (W - padR) + '" y2="' + base +
       '" stroke="var(--axis)" stroke-width="1"/>';
  s += '<line x1="' + padL + '" y1="' + padT + '" x2="' + padL + '" y2="' + base +
       '" stroke="var(--axis)" stroke-width="1"/>';
  const NT = 4;
  for (let i = 0; i <= NT; i++) {
    const x = padL + pw * i / NT;
    s += '<line x1="' + x + '" y1="' + base + '" x2="' + x + '" y2="' + (base + 3) +
         '" stroke="var(--axis)" stroke-width="1"/>';
    const anchor = i === 0 ? "start" : i === NT ? "end" : "middle";
    s += '<text x="' + x + '" y="' + (H - 2) + '" font-size="8" text-anchor="' + anchor +
         '" fill="var(--text-muted)">' + f2(lo + (hi - lo) * i / NT) + "</text>";
  }
  s += "</svg>";
  svg.outerHTML = s;

  /* brush — values map off the plot area, which now starts at padL */
  const band = el.querySelector(".brushband");
  let startX = null;
  const toVal = (px) => lo + (hi - lo) * Math.max(0, Math.min(1, (px - padL) / pw));
  plot.addEventListener("pointerdown", (ev) => {
    startX = ev.clientX - plot.getBoundingClientRect().left;
    plot.setPointerCapture(ev.pointerId);
  });
  plot.addEventListener("pointermove", (ev) => {
    if (startX == null) return;
    const x = ev.clientX - plot.getBoundingClientRect().left;
    band.style.display = "block";
    band.style.left = Math.min(startX, x) + "px";
    band.style.width = Math.abs(x - startX) + "px";
  });
  plot.addEventListener("pointerup", (ev) => {
    if (startX == null) return;
    const x = ev.clientX - plot.getBoundingClientRect().left;
    const wpx = Math.abs(x - startX);
    band.style.display = "none";
    if (wpx < 5) delete st.filters[key];           /* a click clears this axis */
    else st.filters[key] = [toVal(Math.min(startX, x)), toVal(Math.max(startX, x))];
    startX = null;
    renderAll();
  });
  plot.addEventListener("pointercancel", () => { startX = null; band.style.display = "none"; });
}

/* ==================================================== D: local exploration */
function renderD() {
  renderD1();
  renderD2();
  renderD3();
}

function selConfigs() {
  return st.sel.map(findCand).filter(Boolean);
}

function renderD1() {
  const host = $("d1");
  const cs = selConfigs();
  $("d1-clear").hidden = !cs.length;
  if (!cs.length) {
    host.innerHTML = '<p class="hint">＋담기로 설정을 담으세요</p>';
    return;
  }
  const T = st.catalog.tokens;
  const qs = st.pool.map((c) => c.q).filter((q) => q != null);
  const qlo = qs.length ? Math.min(...qs) : 0, qhi = qs.length ? Math.max(...qs) : 1;
  const b = bestCand();

  host.innerHTML = cs.map((c, i) => {
    const k = keyOf(c);
    const isPred = k === st.pred, isBest = b && keyOf(b) === k;
    const qn = c.q != null && qhi > qlo ? (c.q - qlo) / (qhi - qlo) : null;
    /* Four of these have to stand in the tray without scrolling, so the card
       is two columns: the thumbnail (with the policy-preference bar tucked
       under it, where the column is otherwise empty) and a text stack whose
       head row carries the reward instead of spending a line on it. */
    return '<div class="dcard' + (isPred ? " pred" : "") + '" data-k="' + esc(k) + '">' +
      '<div class="dcthumb">' +
        '<canvas width="108" height="86" style="border-color:' + methodColor(c.method) + '" data-i="' + i + '"></canvas>' +
        (qn != null
          ? '<div class="qrow" title="정책 선호도 V(s)"><span>선호</span>' +
            '<span class="qbar"><i style="width:' + (100 * qn).toFixed(0) + '%"></i></span>' +
            "<span>" + f2(c.q) + "</span></div>"
          : "") +
      "</div>" +
      "<div>" +
        '<div class="dc-head"><span class="mchip"><span class="dot" style="background:' +
          methodColor(c.method) + '"></span>' + esc(c.method.toUpperCase()) + "</span>" +
          (isPred ? '<span class="dbadge pred">RL 예측</span>' : "") +
          (isBest ? '<span class="dbadge best">R 최대</span>' : "") +
          '<span class="dr"><small>R</small>' + f3(c.reward) + "</span></div>" +
        '<div class="dparams" title="' + esc(PT(c.params)) + '">' + esc(PT(c.params)) + "</div>" +
        '<div class="dmets">' + st.catalog.metrics.map((m) =>
          "<span>" + esc(T.metric_labels[m].replace(/\(.*\)/, "").trim()) + " <b>" + f3(c.metrics[m]) + "</b></span>").join("") +
        "</div>" +
        '<div class="dacts"><button data-act="show">크게 보기</button>' +
        '<button data-act="detail">자세히</button>' +
        '<button data-act="drop">빼기</button></div>' +
      "</div></div>";
  }).join("");

  host.querySelectorAll(".dcard").forEach((card, i) => {
    const c = cs[i];
    const cv = card.querySelector("canvas");
    if (c.thumb) drawThumb(cv, c.thumb, thumbPalette(c));
    card.querySelector('[data-act="show"]').addEventListener("click", () => showConfig(c));
    card.querySelector('[data-act="detail"]').addEventListener("click", () => showOverlay(c));
    card.querySelector('[data-act="drop"]').addEventListener("click", () => toggleSelect(keyOf(c)));
  });
}

/* D2: which (기법·파라미터 값) tokens the pinned configs share. */
function renderD2() {
  const host = $("d2");
  const cs = selConfigs();
  if (cs.length < 2) {
    host.innerHTML = '<p class="hint">2개 이상 담으면 나타납니다</p>';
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

/* D3: the distribution of one parameter over the filter-passing pool. */
function renderD3() {
  const host = $("d3");
  if (!st.pool.length) { host.innerHTML = '<p class="hint">실행하면 나타납니다</p>'; return; }
  const pname = $("d3-param").value;
  const grid = [];
  Object.entries(st.catalog.search_space).forEach(([m, sp]) => {
    if (sp[pname]) sp[pname].forEach((v) => { if (!grid.includes(v)) grid.push(v); });
  });
  grid.sort((a, b) => a - b);
  if (!grid.length) { host.innerHTML = '<p class="hint">이 파라미터를 쓰는 기법이 없습니다.</p>'; return; }

  const counts = grid.map(() => 0), selCounts = grid.map(() => 0);
  st.pool.filter(passesFilters).forEach((c) => {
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
  setMsg("군집 설명 계산 중…");
  try {
    if (!st.details[k]) {
      st.details[k] = await api("/api/explain", {
        session_id: st.sessionId, method: c.method, params: c.params,
      });
    }
    const D = Object.assign(payloadD(), st.details[k]);
    $("overlay-title").textContent = c.method.toUpperCase() + " · " + PT(c.params);
    $("overlay-sub").textContent = "군집 설명 · 모델 비교 · 데이터 분석 — 후보 썸네일을 누르면 그 설정으로 전환됩니다.";
    /* unhide BEFORE rendering — canvases painted at display:none measure 0×0 */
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
  renderCenter();
  renderC();
  renderD();
}

boot().catch((e) => setMsg("초기화 실패: " + e.message, true));
})();
