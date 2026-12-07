/* DimTune 스튜디오 — 앱 제어 로직.
 *
 * 서버 호출: /api/session, /intent, /api/candidates, /api/evaluate(설정별),
 * /api/policy(RL 예측), /api/explain(표시 중인 설정, memoized).
 * 가중치 슬라이더는 서버와 같은 식(DimTuneViz.reward)으로 브라우저에서
 * 재채점하고, 정책만 debounce 후 한 번 다시 묻는다.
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

// 칩에는 짧은 라벨, 입력창에는 문장.
const EXAMPLES = [
  { k: "군집 분리", t: "군집이 잘 나뉘어 보이게 해줘" },
  { k: "전역 거리", t: "전체적인 거리 관계를 유지해줘" },
  { k: "이웃 세밀", t: "이웃 관계를 세밀하게 보고 싶어" },
  { k: "왜곡 적게", t: "왜곡 없이 신뢰할 수 있게" },
];

const PRED_COLOR = "#e34948";

/* 지표 열의 짧은 머리글 — 356px 레일에서 한 줄에 들어가야 한다. */
const SHORT_METRIC = {
  trustworthiness: "신뢰",
  continuity: "연속",
  knn_accuracy: "kNN",
  distance_correlation: "거리",
};
function shortMetric(m) {
  return SHORT_METRIC[m] || st.catalog.tokens.metric_labels[m].replace(/\s*[(（].*$/, "");
}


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
  early_exaggeration: "크게 하면 초반에 군집 사이를 더 벌리는 편",
};

const st = {
  catalog: null,
  source: "builtin",
  sessionId: null,
  dataset: null,
  intentText: "",
  weights: {},          // live weights (slider-editable)
  weightsEdited: false, // 사용자가 직접 조절했는가 — [보기]가 덮어쓰지 않게
  intentWeights: {},    // what the intent sentence produced
  pool: [],             // every evaluated config {method, params, metrics, reward, thumb, q?, visited?}
  showing: null,        // keyOf the config drawn large in B
  detail: null,         // /api/explain payload for the shown config
  pred: null,           // the RL policy's predicted config key, or null
  trajectory: [],       // the policy's grid walk [{method, params, reward}]
  sel: [],              // D-panel pins, ordered list of keys
  details: {},          // keyOf -> /api/explain result (memoized per session run)
  view: "main",         // which figure is on screen: main | core
  featName: null,       // 변수 분포에서 보고 있는 변수
  profSort: "abs",      // 군집 성격 정렬: abs | high | low | name | cluster
  overlay: null,        // 열려 있는 오버레이: compare | corr | interp | detail
  candSort: null,       // 후보 표 정렬 열
  candDesc: true,       // 내림차순?
  cmpParam: null,       // 설정 비교 오버레이의 파라미터 선택
  policyOn: false,
  profile: null,       // 실행 전에 보여주는 원본 데이터 성질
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
  $("run-label").textContent = on ? (label || "보는 중…") : "보기";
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
  const g1 = document.createElement("optgroup"); g1.label = "내장";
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
    /* 새 문장을 쓰면 그 문장이 비중을 다시 제안한다 */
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

  /* D: 결과 해석 (LLM 자리) */
  /* 데이터 패널 */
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

/** 입력창 내용과 일치하는 예시 칩을 눌린 상태로 둔다. */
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
  // 실행 규모는 버튼 위에만 표시한다. 기법마다 격자 크기가 달라 실제 개수를 센다.
  const per = +$("per-method").value;
  const n = selectedMethods().reduce((sum, m) => {
    const space = st.catalog.search_space[m] || {};
    const grid = Object.values(space).reduce((a, v) => a * v.length, 1);
    return sum + Math.min(per, grid);
  }, 0);
  $("run-count").textContent = n ? " · " + n + "개" : "";
}

/* 돌리기 전에는 결과를 만들지 않는다. 대신 투영과 무관한 데이터 자체 —
   변수 분포와 변수 간 관계 — 를 먼저 띄운다. 이건 차원 축소를 거치지 않은
   원본의 성질이라, 어떤 설정을 고르든 달라지지 않는다. 군집 성격만은 그림
   위 군집에서 나오므로 실행 후에 채워진다. */
async function loadProfile() {
  if (st.busy || st.source !== "builtin") return;
  if (!st.catalog.builtin.includes($("ds-select").value)) return;
  busy(true, "데이터 읽는 중…");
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
  busy(true, "실행 중…");
  setMsg("");
  try {
    await ensureSession();

    st.intentText = $("intent").value.trim();
    st.intentWeights = st.intentText
      ? (await api("/intent", { text: st.intentText })).weights
      : uniformWeights();
    /* 3단계에서 직접 맞춘 비중이 있으면 그걸로 계산한다. 의도 문장은 비중을
       '제안'할 뿐이라, 손으로 고친 값을 실행이 되돌리면 안 된다. */
    if (!st.weightsEdited) {
      st.weights = Object.assign({}, st.intentWeights);
      renderSliders();
    }

    const methods = selectedMethods();
    if (!methods.length) throw new Error("비교할 기법을 하나 이상 선택하세요.");
    const { configs } = await api("/api/candidates",
      { methods: methods, per_method: +$("per-method").value });

    st.pool = []; st.pred = null; st.trajectory = []; st.sel = [];
    st.details = {}; st.detail = null; st.showing = null;
    DimTuneViz.clearSelection();
    st.interp = null;
    for (let i = 0; i < configs.length; i++) {
      setProgress(i, configs.length, configs[i].method.toUpperCase() + " 평가 중");
      await ensureCandidate(configs[i].method, configs[i].params);
    }

    if (st.policyOn && $("use-policy").checked) {
      setProgress(configs.length, configs.length, "RL 예측");
      await refreshPolicy();
    }

    /* 로컬 탐색은 RL 예측 · 보상 최대 · 차순위로 채워서 시작한다.
       설정 매트릭스는 2개 이상 담겨야 의미가 있다. */
    st.sel = [];
    if (st.pred) st.sel.push(st.pred);
    const b = bestCand();
    if (b && !st.sel.includes(keyOf(b))) st.sel.push(keyOf(b));
    for (const c of st.pool.slice().sort((x, y) => y.reward - x.reward)) {
      if (st.sel.length >= 3) break;
      if (!st.sel.includes(keyOf(c))) st.sel.push(keyOf(c));
    }

    setProgress(configs.length, configs.length, "군집 설명");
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

/* 예측은 w의 함수다 — 슬라이더를 따라가되 입력마다 다시 묻진 않는다. */
let policyTimer = null;
function schedulePolicyRefresh() {
  if (!(st.policyOn && $("use-policy").checked && st.sessionId && st.pool.length)) return;
  clearTimeout(policyTimer);
  policyTimer = setTimeout(async () => {
    try {
      const prevPred = st.pred;
      setMsg("RL 예측 갱신 중…");
      await refreshPolicy();
      if (st.pred && !st.sel.includes(st.pred)) {
        st.sel = [st.pred].concat(st.sel.filter((k) => k !== prevPred));
      }
      renderAll();
      setMsg("");
    } catch (e) {
      setMsg("RL 예측 갱신 실패 · " + e.message, true);
    }
  }, 700);
}

/* --------------------------------------------------- weights & expert(A) */
function rescore() {
  st.pool.forEach((c) => { c.reward = DimTuneViz.reward(c.metrics, st.weights); });
  queueRender();
  schedulePolicyRefresh();
}

/* 슬라이더 드래그를 프레임당 한 번의 리페인트로 합친다
   (백그라운드 탭 대비 타이머 보조). */
let renderQueued = false;
function queueRender() {
  if (renderQueued) return;
  renderQueued = true;
  const go = () => { if (!renderQueued) return; renderQueued = false; renderAll(); };
  requestAnimationFrame(go);
  setTimeout(go, 120);
}

/** 접힌 상태에서도 지금 기준이 무엇인지 한눈에. */
function renderWeightSummary() {
  const ms = st.catalog.metrics;
  const top = ms.slice().sort((a, b) => (st.weights[b] || 0) - (st.weights[a] || 0))[0];
  const uniform = ms.every((m) => Math.abs((st.weights[m] || 0) - 1 / ms.length) < 1e-6);
  $("w-summary").textContent = uniform
    ? "· 네 지표 같은 비중"
    : "· " + (MET_SHORT[top] || top) + " " + pct(st.weights[top] || 0);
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
    : '<p class="hint">조절할 파라미터 없음</p>';
}

async function runExpert() {
  if (st.busy) return;
  if (!st.sessionId) { setMsg("먼저 분석을 실행하세요.", true); return; }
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
    setMsg("");
  } catch (e) {
    setMsg(e.message, true);
  } finally {
    busy(false);
  }
}

/* ============================================== 결과 그림 + 후보 스트립 */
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

/** DimTuneViz 패널들이 공통으로 받는 payload. */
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

/** 보기에 따라 바뀌는 그림 설명. */
function updateCaption() {
  if (!st.detail) return;
  const q = st.detail.clusters_quality || {}, cur = st.detail.showing;
  const isPred = st.showing === st.pred;
  const head = "<b>" + esc(cur.method.toUpperCase()) + "</b> · " + esc(PT(cur.params)) +
    (isPred ? ' · <b style="color:' + PRED_COLOR + '">RL 예측</b>' : "") +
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

/** 그림 아래 요약 — 줄글 대신 눈금 세 줄. 무엇을 크게 봤는지(가중치 막대),
 *  이 설정이 후보 사이 어디인지(점수 띠), 얼마나 믿을지(보존 미터). */
function renderExplain() {
  const el = $("explain");
  const cur = findCand(st.showing);
  if (!cur || !st.detail) { el.innerHTML = ""; return; }
  const ms = st.catalog.metrics;
  const T = st.catalog.tokens;
  const uniform = ms.every((m) => Math.abs((st.weights[m] || 0) - 1 / ms.length) < 1e-6);

  /* --- 1줄: 의도 -> 가중치. 한 줄짜리 누적 막대가 "무엇을 크게 봤나"를 바로 보여준다. */
  const segs = ms.map((m, i) => ({
    m: m, w: st.weights[m] || 0, label: MET_PHRASE[m],
    color: T.categorical[i % T.categorical.length],
  })).filter((x) => x.w > 0.001).sort((a, b) => b.w - a.w);
  const wbar = '<div class="xbar">' + segs.map((x) =>
    '<i style="width:' + (100 * x.w).toFixed(1) + "%;background:" + x.color + '" title="' +
    esc(x.label) + " " + pct(x.w) + '"><span>' + esc(x.label) + " " + pct(x.w) +
    "</span></i>").join("") + "</div>";
  /* --- 2줄: 후보 사이에서의 위치. 점수 축 위에 모든 후보를 눈금으로 깔고 현재를 강조. */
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

  /* --- 3줄: 믿을 수 있나. 이웃을 잃은 점의 비율을 그대로 길이로. */
  const q = st.detail.clusters_quality || {};
  const lost = q.low_reliability_share;
  const warn = lost != null && lost > 0.25;
  const trust = lost == null ? "" :
    '<div class="xrow"><span class="xlab">왜곡</span>' +
    '<span class="xmeter' + (warn ? " warn" : "") + '"><i style="width:' +
    (100 * Math.min(1, lost)).toFixed(1) + '%"></i></span>' +
    '<span class="xval"><b>' + pct(lost) + "</b></span>" +
    (warn ? '<span class="xnote">거리 해석 주의</span>' : "") + "</div>";

  el.innerHTML =
    '<div class="xrow"><span class="xlab">기준</span>' + wbar + "</div>" +
    '<div class="xrow"><span class="xlab">점수</span>' + scale +
      '<span class="xval"><b>' + f3(cur.reward) + "</b> · " + rank + "/" + st.pool.length +
      (rec && keyOf(rec) === st.showing ? " · 추천" : "") + "</span></div>" +
    trust;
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
  bits.push("그림 위 군집 " + share(idx.map((i) => S.cluster[i])).map(([v, r]) => "C" + v + " " + pct(r)).join(" · "));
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
  /* 줄글 대신 눈금으로 — 군집 성격 표와 같은 좌우 막대·같은 눈금. */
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

  /* 클릭한 점 자체의 값 — 어느 점을 눌렀는지가 카드에 남아야 비교가 된다. */
  const S = st.detail.scatter || {};
  const i = hit.point;
  const ptRows = (i == null) ? "" :
    '<div class="cc-pt"><div class="cc-pth">클릭한 점 #' +
      (S.index ? S.index[i] : i) + "</div>" +
    (S.label ? '<div class="cc-ptr"><span>실제 라벨</span><b>' + esc(String(S.label[i])) + "</b></div>" : "") +
    '<div class="cc-ptr"><span>이웃 보존율</span><b>' + pct(S.reliability[i]) + "</b></div>" +
    (S.core ? '<div class="cc-ptr"><span>군집 핵심도</span><b>' + f2(S.core[i]) + "</b></div>" : "") +
    "</div>";

  const meter = (label, v, color) =>
    '<div class="cc-m"><span>' + label + "</span>" +
    '<span class="cc-mb"><i style="width:' + (100 * Math.min(1, v)).toFixed(0) +
    "%;background:" + color + '"></i></span>' +
    "<b>" + pct(v) + "</b></div>";

  card.innerHTML =
    '<div class="cc-head"><span class="dot" style="background:' + col + '"></span><b>군집 C' + c.id +
    '</b><span class="cc-n2">' + c.size.toLocaleString() + "개</span>" +
    '<button type="button" class="cc-x" aria-label="닫기">✕</button></div>' +
    '<div class="cc-meters">' +
      meter("비중", c.share, col) +
      (c.purity != null ? meter("순도 · " + esc(String(c.dominant_label)), c.purity, col) : "") +
      meter("이웃 보존", c.reliability, "var(--series-1)") +
    "</div>" +
    '<div class="cc-sub"><span>낮음</span><span>이 군집을 만드는 변수</span><span>높음</span></div>' +
    feats +
    ptRows +
    '<div class="cc-foot">설정을 바꾸면 군집도 달라짐' +
    ' <button type="button" class="link cc-more">전체 설명</button></div>';
  card.hidden = false;
  st.ccardKey = st.showing;
  makeDraggable(card, card.querySelector(".cc-head"));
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
  const el = $("interp");
  if (el) el.innerHTML = '<p class="hint">해석 만드는 중…</p>';
  try {
    const r = await api("/api/interpret", { facts: interpFacts() });
    if (st.showing !== key) return;
    st.interp = { key: key, r: r };
    renderInterp();
  } catch (e) {
    if ($("interp")) $("interp").innerHTML = '<p class="hint">' + esc(e.message) + "</p>";
  }
}

/** 한 줄 정리 — 그림을 가리지 않도록 '담은 설정 비교'와 같은 오버레이로. */
function showInterpOverlay() {
  if (!st.detail) return;
  const cur = findCand(st.showing) || {};
  st.overlay = "interp";
  $("overlay-title").textContent = "한 줄 정리";
  $("overlay-sub").textContent =
    (cur.method || "").toUpperCase() + " · " + PT(cur.params || {});
  $("overlay").hidden = false;
  $("overlay-body").innerHTML =
    '<section><div class="interp-act">' +
      '<button class="secondary" id="interp-run">해석 만들기</button>' +
      '<span class="hint" style="margin:0">계산된 값만 근거로 문장을 만듭니다</span>' +
    '</div><div id="interp"></div></section>';
  $("overlay-body").scrollTop = 0;
  $("interp-run").addEventListener("click", runInterpret);
  renderInterp();
}

function renderInterp() {
  $("interp-open").disabled = !st.detail;
  const el = $("interp");
  if (!el) return;                       /* 오버레이가 닫혀 있으면 그릴 곳이 없다 */
  if (!st.interp || st.interp.key !== st.showing) {
    el.innerHTML = '<p class="hint">지금 보는 그림(' +
      esc((findCand(st.showing) || {}).method || "").toUpperCase() +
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

/* 후보 설정 표 — 설정값과 점수를 한 화면에. 셀 배경이 곧 막대다. */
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
                        n_neighbors: "이웃", min_dist: "간격" };
  const cols = paramColumns().map((k) => ({
    key: k, label: SHORT_PARAM[k] || k, full: k, kind: "param",
    get: (c) => (k in c.params ? c.params[k] : null),
    fmt: (v) => String(v),
  }));
  const f3s = (v) => f3(v).replace(/^0\./, ".");
  cols.push({ key: "reward", label: "R", full: "의도 가중 보상", kind: "score",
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

  /* 각 열 눈금은 후보 전체 기준 — 셀 배경이 그 열에서의 위치를 그대로 보여준다. */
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
  const head = "<tr><th class=\"ct-m\">기법</th>" +
    cols.map((cl) => '<th class="ct-' + cl.kind + '" data-sort="' + esc(cl.key) + '" title="' +
      esc(cl.full || cl.label) + ' — 눌러서 정렬">' + esc(cl.label) + arrow(cl.key) + "</th>").join("") +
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
      (k === bk ? '<b class="star" title="점수 최대">★</b>' : "") +
      (k === st.pred ? '<b class="rl" title="RL 예측">RL</b>' : "") +
      esc(c.method.toUpperCase()) + "</td>" +
      cells +
      '<td class="ct-pin"><button class="pin' + (pinned ? " on" : "") +
      '" type="button" title="설정 비교에 담기">' + (pinned ? "✓" : "+") + "</button></td></tr>";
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

/** 정책의 탐색 경로 — 칩을 누르면 그 단계를 본다. */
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

/** 담은 설정 개수 — 비교 오버레이로 들어가는 입구. */
function renderCmpButton() {
  const b = $("cmp-open");
  b.hidden = !st.pool.length;
  b.textContent = st.sel.length ? "담은 설정 비교 · " + st.sel.length + "개" : "설정 비교";
}


/** 고정 크기 캔버스에 그리는 작은 산점도. */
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

/** 떠 있는 카드를 손잡이로 끌어 옮긴다. 자리를 한 번 옮기면 그 뒤로는
 *  다시 그려도 그 자리를 지킨다(사용자가 정한 위치가 우선). */
function makeDraggable(el, handle) {
  if (el._drag) return;
  el._drag = true;
  handle.addEventListener("pointerdown", (ev) => {
    if (ev.target.closest("button")) return;
    ev.preventDefault();
    const host = el.offsetParent || el.parentElement;
    const hb = host.getBoundingClientRect(), b = el.getBoundingClientRect();
    const ox = ev.clientX - b.left, oy = ev.clientY - b.top;
    /* 포인터 캡처는 있으면 좋지만 없어도 끌 수 있어야 한다 — 이동/종료는
       window에서 듣는다. 캡처에만 기대면 실패 시 드래그가 통째로 죽는다. */
    try { handle.setPointerCapture(ev.pointerId); } catch (e) { /* 캡처 불가 */ }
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
      try { handle.releasePointerCapture(ev.pointerId); } catch (e) { /* 이미 해제 */ }
    };
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
  });
}

/* ===================================================== 데이터 패널 (우측) */
function renderD() {
  renderStrip();
  renderProfile();
  renderHist();
  renderCorr();
  /* 값이 없는 칸은 안내문을 남기지 않고 통째로 감춘다. */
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

/* ---- 군집 성격: 변수 이름이 아니라 치우친 방향과 크기를 그린다 --------- */
function renderProfile() {
  const host = $("dprofile");
  const cl = st.detail && st.detail.clusters;
  /* 비어 있는 칸이 남는 높이를 먹으면 아래 내용이 바닥으로 밀린다. */
  host.classList.toggle("waiting", !cl || !cl.length);
  if (!cl || !cl.length) { host.innerHTML = ""; return; }
  const T = st.catalog.tokens;
  const color = (i) => (i >= 0 && i < T.categorical.length ? T.categorical[i] : T.other);

  /* 군집별로 칸을 나누면 "C0 안에서의 순위"만 보인다. 전부 한 축에 올리고
     어느 군집인지는 점으로만 찍는다. 무엇을 먼저 보고 싶은지는 정렬로 고른다. */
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
  /* 눈금은 전체 기준 — 정렬을 바꿔도 막대 길이의 뜻이 달라지면 안 된다. */
  const maxEff = Math.max(0.5, ...rows.map((r) => Math.abs(r.effect)));

  const legend = '<div class="cplegend">' + cl.map((c) =>
    '<span title="' + esc(c.size + "개 · " + pct(c.share) +
      (c.purity != null ? " · 주로 " + c.dominant_label + " " + pct(c.purity) : "")) + '">' +
    '<i style="background:' + color(c.id) + '"></i>C' + c.id +
    (c.purity != null ? " 주로 <b>" + esc(String(c.dominant_label)) + "</b>" : "") +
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

  /* 머리글을 누르면 그 기준으로 정렬 — 후보 설정 표와 같은 조작. */
  const mark = (m) => (mode === m ? " ▾" : "");
  host.innerHTML = legend +
    '<table class="ptable">' +
    '<colgroup><col class="p-n"><col class="p-b"><col class="p-v"></colgroup>' +
    '<thead><tr>' +
    '<th data-sort="' + (mode === "name" ? "cluster" : "name") + '" title="변수 이름순 · 다시 누르면 군집별">' +
      "변수" + mark("name") + (mode === "cluster" ? " ▾" : "") + "</th>" +
    '<th data-sort="abs" title="치우침이 큰 순">' +
      '<span class="pth-ax"><span>낮음</span><span class="pth-k">치우침' + mark("abs") +
      "</span><span>높음</span></span></th>" +
    '<th data-sort="' + (mode === "high" ? "low" : "high") + '" title="높은 순 · 다시 누르면 낮은 순">' +
      "값" + (mode === "high" ? " ▾" : mode === "low" ? " ▴" : "") + "</th>" +
    "</tr></thead><tbody>" + body + "</tbody></table>";

  host.querySelectorAll("th[data-sort]").forEach((th) => {
    th.addEventListener("click", () => {
      st.profSort = th.dataset.sort;
      $("prof-sort").value = st.profSort;
      renderProfile();
    });
  });
}

/* ---- 변수 분포: 고른 변수 하나를 군집별로 겹쳐 그린다 ---------------- */
/** 실행했으면 그림의 군집 기준, 아니면 원본(라벨 기준) 프로파일. */
function profileSource() {
  return st.detail || st.profile || null;
}

/** 분포·관계를 나눈 기준의 색과 이름. */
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
  /* 선택은 설정을 바꿔도 유지한다 — 같은 변수를 여러 그림에서 보는 게 핵심 */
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
  /* 군집별로 반투명하게 겹쳐 그린다 — 어디서 갈라지는지가 읽히게 */
  f.hist.forEach((counts, ci) => {
    counts.forEach((v, b) => {
      if (!v) return;
      const h = ph * v / cmax;
      svg += '<rect x="' + (padL + b * bw).toFixed(2) + '" y="' + (padT + ph - h).toFixed(2) +
        '" width="' + Math.max(0.6, bw - 0.6).toFixed(2) + '" height="' + h.toFixed(2) +
        '" fill="' + color(F.clusters[ci]) + '" opacity="0.55"/>';
    });
  });
  /* 군집 평균 눈금 */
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

/* ---- 변수 간 관계: 가장 센 쌍 목록 또는 히트맵, 둘 다 이 칸 안에서 ----- */
/** 상관 히트맵을 크게 — '담은 설정 비교'와 같은 오버레이. */
function showCorrOverlay() {
  const R = (profileSource() || {}).relations;
  if (!R || !R.m.length) return;
  st.overlay = "corr";
  $("overlay-title").textContent = "변수 간 상관";
  $("overlay-sub").textContent = "빨강 = 같이 커짐 · 파랑 = 반대로 움직임 · 변수 " +
    Math.min(20, R.names.length) + "개";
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

/** 히트맵. `big`이면 오버레이용으로 크게 그린다. */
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
  let g = '<svg class="chgrid" viewBox="0 0 ' + W + " " + H + '" role="img" aria-label="변수 간 상관"' +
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
    '<p class="chnote"><span><i style="background:var(--diverging-high)"></i>같이 커짐</span>' +
    '<span><i style="background:var(--diverging-low)"></i>반대로</span></p>';
}

/** 담아 둔 설정끼리의 비교 — 표 · 공유 파라미터 · 값 분포. */
function showCompareOverlay() {
  const pset = new Set();
  Object.values(st.catalog.search_space).forEach((sp) => Object.keys(sp).forEach((k) => pset.add(k)));
  const params = Array.from(pset);
  const cur = st.cmpParam && params.includes(st.cmpParam) ? st.cmpParam : params[0];
  st.cmpParam = cur;

  $("overlay-title").textContent = "담은 설정 비교";
  $("overlay-sub").textContent = st.sel.length + "개 담김 · 후보 " + st.pool.length + "개 기준";
  $("overlay").hidden = false;
  $("overlay-body").innerHTML =
    '<section><h2>설정별 점수</h2><div class="card" id="ov-d1"></div></section>' +
    '<section><h2>공유하는 설정 값</h2>' +
    '<p class="lede">같은 줄에 점이 이어져 있으면 그 값을 함께 쓰는 설정들입니다.</p>' +
    '<div class="card" id="ov-d2"></div></section>' +
    '<section><h2>파라미터 값 분포</h2>' +
    '<div class="controls"><label class="inline">파라미터 <select id="ov-d3p">' +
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
  $("overlay-sub").textContent = st.sel.length + "개 담김 · 후보 " + st.pool.length + "개 기준";
}



/** 열 하나의 눈금 — 후보 전체(pool)의 관측 범위. 담은 것끼리만 재면 항상
 *  최솟값이 0이 되어 "제일 나쁨"처럼 보인다. */
function colScale(get) {
  const vs = st.pool.map(get).filter((v) => v != null && isFinite(v));
  if (!vs.length) return null;
  let lo = Math.min(...vs), hi = Math.max(...vs);
  if (hi - lo < 1e-9) { lo -= 0.005; hi += 0.005; }
  return { lo: lo, hi: hi, at: (v) => 0.1 + 0.9 * (v - lo) / (hi - lo) };
}

/** 값 하나를 숫자 + 막대 셀로. 소수점 앞 0은 떼서 폭을 아낀다. */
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
    host.innerHTML = '<p class="hint">후보 썸네일의 ＋담기로 설정을 모으세요</p>';
    return;
  }
  const T = st.catalog.tokens;
  const b = bestCand();
  const hasQ = cs.some((c) => c.q != null);

  const cols = [{ key: "reward", label: "R", full: "의도 가중 보상 R",
                  get: (c) => c.reward, digits: 3 }];
  st.catalog.metrics.forEach((m) => cols.push({
    key: m, label: shortMetric(m), full: T.metric_labels[m],
    get: (c) => c.metrics[m], digits: 3,
  }));
  if (hasQ) cols.push({ key: "q", label: "선호", full: "정책 선호도 V(s)",
                        get: (c) => c.q, digits: 2, red: true });
  cols.forEach((col) => { col.sc = colScale(col.get); });

  const head = "<tr><th class=\"h-cfg\">설정</th>" + cols.map((col) =>
    '<th title="' + esc(col.full) +
    (col.sc ? " · 막대 눈금 " + f2(col.sc.lo) + "–" + f2(col.sc.hi) : "") +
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
          (isBest ? '<span class="dbadge best">최대</span>' : "") + "</div>" +
        '<div class="dparams" title="' + esc(PT(c.params)) + '">' + esc(PT(c.params)) + "</div>" +
        '<div class="dacts"><button data-act="show">크게 보기</button>' +
        '<button data-act="detail">자세히</button>' +
        '<button data-act="drop">빼기</button></div>' +
      "</td>" +
      cols.map((col) => barCell(col.get(c), col.sc, col.red ? PRED_COLOR : mc, col.digits)).join("") +
      "</tr>";
  }).join("");

  host.innerHTML = '<table class="dtable"><thead>' + head + "</thead><tbody>" + body +
    "</tbody></table>" +
    '<p class="dtnote">막대 = 후보 ' + st.pool.length + "개 중 위치</p>";

  host.querySelectorAll("tbody tr").forEach((row, i) => {
    const c = cs[i];
    row.querySelector('[data-act="show"]').addEventListener("click", () => showConfig(c));
    row.querySelector('[data-act="detail"]').addEventListener("click", () => showOverlay(c));
    row.querySelector('[data-act="drop"]').addEventListener("click", () => toggleSelect(keyOf(c)));
    row.querySelector('[data-act="show"]').addEventListener("click", () => { $("overlay").hidden = true; });
  });
}

/* 담은 설정들이 공유하는 (기법·파라미터 값) 토큰. */
function renderD2(host) {
  const cs = selConfigs();
  if (cs.length < 2) {
    host.innerHTML = '<p class="hint">2개 이상 담으면 표시</p>';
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

/* 필터를 통과한 후보들에서 한 파라미터의 분포. */
function renderD3(host, pname) {
  if (!st.pool.length) { host.innerHTML = '<p class="hint">실행 후 표시</p>'; return; }
  const grid = [];
  Object.entries(st.catalog.search_space).forEach(([m, sp]) => {
    if (sp[pname]) sp[pname].forEach((v) => { if (!grid.includes(v)) grid.push(v); });
  });
  grid.sort((a, b) => a - b);
  if (!grid.length) { host.innerHTML = '<p class="hint">해당 기법 없음</p>'; return; }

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
  setMsg("군집 설명 계산 중…");
  try {
    if (!st.details[k]) {
      st.details[k] = await api("/api/explain", {
        session_id: st.sessionId, method: c.method, params: c.params,
      });
    }
    const D = Object.assign(payloadD(), st.details[k]);
    $("overlay-title").textContent = c.method.toUpperCase() + " · " + PT(c.params);
    $("overlay-sub").textContent = "후보 썸네일을 누르면 그 설정으로 전환";
    /* 렌더 전에 먼저 unhide — display:none 캔버스는 0×0으로 측정된다 */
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

boot().catch((e) => setMsg("초기화 실패 · " + e.message, true));
})();
