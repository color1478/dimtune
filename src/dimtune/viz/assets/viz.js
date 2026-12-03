/* DimTune result panels — the rendering layer.
 *
 * One implementation, two hosts:
 *   - the static report (`viz/report.py` inlines this file) calls `render()`,
 *     which lays every panel out in one column;
 *   - the studio page places panels individually via `DimTuneViz.panels.*`,
 *     because its layout is a fixed app shell (top / left / centre / right).
 *
 * Public surface:
 *   DimTuneViz.render(rootEl, data)     the whole stack, in reading order
 *   DimTuneViz.panels.<name>(el, data)  one panel into one element
 *   DimTuneViz.setMode(m)               scatter colour mode; redraws in place
 *   DimTuneViz.setCoreCut(v)            핵심–주변 threshold; redraws in place
 *   DimTuneViz.reward(metrics, w)       the JS twin of metrics.weighted_reward
 *
 * When `data.interactive` is true the candidate thumbnails become buttons and
 * clicking one fires a `dimtune:select` CustomEvent carrying the candidate.
 */
window.DimTuneViz = (function () {
"use strict";

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const f2 = (v) => (v == null ? "—" : (+v).toFixed(2));
const f3 = (v) => (v == null ? "—" : (+v).toFixed(3));
const pct = (v) => (v == null ? "—" : (100 * v).toFixed(1) + "%");

function paramText(p) {
  const keys = Object.keys(p || {});
  if (!keys.length) return "파라미터 없음";
  return keys.map((k) => k + "=" + p[k]).join(" · ");
}

/* The JS twin of dimtune.metrics.weighted_reward — weights of unavailable
   metrics (knn_accuracy on unlabeled data) are redistributed, not dropped.
   Kept in sync deliberately: the studio re-scores candidates on a weight
   slider without a server round trip, and the two must agree. */
function reward(metrics, weights) {
  const avail = Object.keys(metrics).filter((k) => metrics[k] != null);
  if (!avail.length) return 0;
  let total = 0;
  const w = {};
  avail.forEach((k) => { w[k] = Math.max(0, +(weights || {})[k] || 0); total += w[k]; });
  if (total <= 0) { avail.forEach((k) => { w[k] = 1; }); total = avail.length; }
  return avail.reduce((s, k) => s + metrics[k] * w[k] / total, 0);
}

function summary(D) {
  const ds = D.dataset, it = D.intent || {};
  const bits = ["<b>" + esc(ds.name) + "</b>",
                ds.n.toLocaleString() + "개 샘플 × " + ds.d.toLocaleString() + "개 변수"];
  if (ds.n_classes) bits.push(ds.n_classes + "개 클래스");
  if (it.text) bits.push("의도: &ldquo;" + esc(it.text) + "&rdquo;");
  return bits.join(" &nbsp;·&nbsp; ");
}

/* ------------------------------------------------------------------ shared */
function colorsOf(D) {
  const T = D._tokens;
  return {
    T: T,
    method: (m) => T.method_colors[m] || T.other,
    /* -1 is the "folded into 기타" slot, so guard both ends — never wrap. */
    cluster: (k) => (k >= 0 && k < T.categorical.length ? T.categorical[k] : T.other),
    seq: (v) => T.sequential[Math.min(T.sequential.length - 1,
                Math.max(0, Math.round(v * (T.sequential.length - 1))))],
  };
}

/** The data <-> pixel mapping, on its own so the zoom maths can be tested.
 *
 *  `domain` = [x0, x1, y0, y1] pins the visible range (that IS the zoom);
 *  without it the extent of the points is used. Scaling is equal-aspect in
 *  both axes — a projection must never be stretched to fill the box — so the
 *  visible range can end up *wider* than the domain asked for, never narrower.
 */
function fitTransform(xs, ys, W, H, pad, domain) {
  let x0, x1, y0, y1;
  if (domain) {
    x0 = domain[0]; x1 = domain[1]; y0 = domain[2]; y1 = domain[3];
  } else {
    x0 = y0 = Infinity; x1 = y1 = -Infinity;
    for (let i = 0; i < xs.length; i++) {
      if (xs[i] < x0) x0 = xs[i]; if (xs[i] > x1) x1 = xs[i];
      if (ys[i] < y0) y0 = ys[i]; if (ys[i] > y1) y1 = ys[i];
    }
  }
  const s = Math.min((W - 2 * pad) / (x1 - x0 || 1), (H - 2 * pad) / (y1 - y0 || 1));
  const ox = pad + ((W - 2 * pad) - s * (x1 - x0)) / 2;
  const oy = pad + ((H - 2 * pad) - s * (y1 - y0)) / 2;
  return {
    px_at: (v) => ox + s * (v - x0),
    py_at: (v) => H - oy - s * (v - y0),
    x_of: (p) => x0 + (p - ox) / s,          /* pixels -> data, for box-select zoom */
    y_of: (p) => y0 + (H - oy - p) / s,
    scale: s, W: W, H: H,
  };
}

/** Pixel rectangle -> zoom domain, padded on every side by `padFrac` of the
 *  selected span so points on the edge of the selection are not clipped.
 *  Returns null for a degenerate box. */
function zoomDomain(t, ax, ay, bx, by, padFrac) {
  const xa = t.x_of(Math.min(ax, bx)), xb = t.x_of(Math.max(ax, bx));
  const ya = t.y_of(Math.max(ay, by)), yb = t.y_of(Math.min(ay, by));   /* y is flipped */
  const w = xb - xa, h = yb - ya;
  if (!(w > 0) || !(h > 0)) return null;
  return [xa - w * padFrac, xb + w * padFrac, ya - h * padFrac, yb + h * padFrac];
}

/** Draw a point cloud on a canvas. `styleFor(i)` may override radius/alpha.
 *  `opts.domain` = [x0, x1, y0, y1] overrides the auto-fit data bounds (zoom). */
function drawPoints(canvas, pts, colors, opts) {
  opts = opts || {};
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const W = Math.max(1, Math.round(rect.width)), H = Math.max(1, Math.round(rect.height));
  canvas.width = W * dpr; canvas.height = H * dpr;
  const g = canvas.getContext("2d");
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);

  const xs = pts.x, ys = pts.y;
  const t = fitTransform(xs, ys, W, H, opts.pad == null ? 14 : opts.pad, opts.domain);
  const px_at = t.px_at, py_at = t.py_at;
  const px = (i) => px_at(xs[i]);
  const py = (i) => py_at(ys[i]);

  const baseR = opts.r || 2.2, baseA = opts.alpha == null ? 0.82 : opts.alpha;
  const order = opts.order || null;   /* draw order: faint marks first */
  for (let n = 0; n < xs.length; n++) {
    const i = order ? order[n] : n;
    const st = opts.styleFor ? opts.styleFor(i) : null;
    g.globalAlpha = st && st.alpha != null ? st.alpha : baseA;
    g.fillStyle = colors[i];
    g.beginPath(); g.arc(px(i), py(i), st && st.r != null ? st.r : baseR, 0, 6.2832); g.fill();
  }
  g.globalAlpha = 1;
  return { px, py, px_at, py_at, x_of: t.x_of, y_of: t.y_of, W: W, H: H };
}

/** Dashed outline around each drawn blob: convex hull of the cluster's points
 *  in pixel space, dropping the farthest 5% from the blob centre so a few stray
 *  points do not balloon the outline, then pushed out a few px. */
function clusterHulls(canvas, geom, S, colors) {
  const g = canvas.getContext("2d");
  const groups = new Map();
  for (let i = 0; i < S.x.length; i++) {
    const k = S.cluster[i];
    if (k < 0) continue;
    if (!groups.has(k)) groups.set(k, []);
    groups.get(k).push([geom.px(i), geom.py(i)]);
  }
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  g.save();
  g.setLineDash([6, 4]); g.lineWidth = 1.6; g.globalAlpha = 0.9; g.lineJoin = "round";
  groups.forEach((pts, k) => {
    if (pts.length < 3) return;
    let cx = 0, cy = 0;
    pts.forEach((p) => { cx += p[0]; cy += p[1]; });
    cx /= pts.length; cy /= pts.length;
    const d = pts.map((p) => Math.hypot(p[0] - cx, p[1] - cy));
    const cut = d.slice().sort((a, b) => a - b)[Math.floor(0.95 * (d.length - 1))];
    const kept = pts.filter((_, j) => d[j] <= cut).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
    if (kept.length < 3) return;
    const lower = [], upper = [];
    for (const p of kept) {
      while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
      lower.push(p);
    }
    for (let j = kept.length - 1; j >= 0; j--) {
      const p = kept[j];
      while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
      upper.push(p);
    }
    const hull = lower.slice(0, -1).concat(upper.slice(0, -1));
    g.strokeStyle = colors.cluster(k);
    g.beginPath();
    hull.forEach((p, j) => {
      const dx = p[0] - cx, dy = p[1] - cy, n = Math.hypot(dx, dy) || 1;
      const x = p[0] + 6 * dx / n, y = p[1] + 6 * dy / n;
      j ? g.lineTo(x, y) : g.moveTo(x, y);
    });
    g.closePath(); g.stroke();
  });
  g.restore();
}

function centroidLabels(canvas, geom, D, colors) {
  const g = canvas.getContext("2d");
  g.font = "700 13px " + getComputedStyle(document.body).fontFamily;
  g.textAlign = "center"; g.textBaseline = "middle"; g.lineJoin = "round";
  D.clusters.forEach((c) => {
    const cx = geom.px_at(c.centroid[0]), cy = geom.py_at(c.centroid[1]);
    g.lineWidth = 5; g.strokeStyle = "#ffffff";   /* halo, so the id survives a dense blob */
    g.strokeText("C" + c.id, cx, cy);
    g.fillStyle = "#0b0b0b";
    g.fillText("C" + c.id, cx, cy);
  });
}

/* ---- zoom -------------------------------------------------------------
   Drag a box on either scatter to zoom into that range; double-click resets.
   The domain is module state, not per-plot, so switching 기본 <-> 핵심–주변
   keeps you looking at the same patch of the embedding. It resets whenever the
   shown config changes — a rectangle from t-SNE means nothing on a PCA plot. */
let zoom = null;        /* [x0, x1, y0, y1] in data coords, or null = fit all */
let zoomPad = 0.08;     /* fraction of the selected span added on every side */
let zoomKey = null;     /* which config the current zoom belongs to */

/* ---- brushing (studio only) --------------------------------------------
   The same drag gesture either zooms or selects, chosen by an explicit mode
   toggle — overloading it would make one of the two undiscoverable. The
   selection is kept as ORIGINAL row indices (S.index), and the scatter's point
   subset is identical for every config, so a selection survives switching
   candidates: "where do these same points land in the other picture?" */
let dragMode = "zoom";  /* "zoom" | "select" */
let selection = null;   /* Set of original row indices, or null */

const ZOOM_HINT = " 그림 위에서 드래그하면 그 범위로 확대되고, 더블클릭하면 전체 보기로 돌아옵니다.";

function resetZoom() {
  if (!zoom) return;
  zoom = null;
  repaintPlots();
}

/** Drop the zoom when the shown config changes — a rectangle picked on t-SNE
 *  coordinates is meaningless on a PCA embedding. */
function syncZoomKey(D) {
  const cur = D.showing || D.best;
  const key = cur.method + "|" + paramText(cur.params);
  if (key !== zoomKey) { zoomKey = key; zoom = null; }
}

function setZoomPad(v) {
  zoomPad = Math.max(0, Math.min(1, +v));
}

function repaintPlots() {
  ["scatter", "core"].forEach((k) => {
    const m = mounted[k];
    if (!m || !m.el.isConnected) return;
    const cv = m.el.querySelector("[data-slot=canvas]");
    if (cv && cv._paint) cv._paint();
  });
}

/** Wire box-select zoom + double-click reset onto one scatter canvas. */
function attachZoom(shell, canvas, tip) {
  const band = document.createElement("div");
  band.className = "rubber";
  shell.appendChild(band);

  let start = null;
  const at = (ev) => {
    const r = canvas.getBoundingClientRect();
    return { x: ev.clientX - r.left, y: ev.clientY - r.top };
  };

  canvas.addEventListener("pointerdown", (ev) => {
    if (ev.button !== 0) return;
    start = at(ev);
    canvas.setPointerCapture(ev.pointerId);
    canvas._dragging = false;      /* not a drag until it moves past the threshold */
    tip.style.opacity = 0;
  });

  canvas.addEventListener("pointermove", (ev) => {
    if (!start) return;
    const p = at(ev);
    if (!canvas._dragging && Math.hypot(p.x - start.x, p.y - start.y) < 6) return;
    canvas._dragging = true;       /* suppresses the hover tooltip while dragging */
    band.style.display = "block";
    band.style.left = Math.min(start.x, p.x) + "px";
    band.style.top = Math.min(start.y, p.y) + "px";
    band.style.width = Math.abs(p.x - start.x) + "px";
    band.style.height = Math.abs(p.y - start.y) + "px";
  });

  const finish = (ev) => {
    if (!start) return;
    const p = at(ev), from = start;
    start = null;
    band.style.display = "none";
    try { canvas.releasePointerCapture(ev.pointerId); } catch (e) { /* already released */ }
    if (!canvas._dragging) {
      /* a plain click: report which drawn blob was hit (studio cluster card) */
      const S = canvas._S, geom = canvas._geom;
      if (canvas._clickable && S && geom) {
        let bi = -1, bd = 14 * 14;
        for (let i = 0; i < S.x.length; i++) {
          const dx = geom.px(i) - p.x, dy = geom.py(i) - p.y, d = dx * dx + dy * dy;
          if (d < bd) { bd = d; bi = i; }
        }
        shell.dispatchEvent(new CustomEvent("dimtune:cluster", { bubbles: true,
          detail: bi < 0 ? null : { id: S.cluster[bi], x: p.x, y: p.y } }));
      }
      return;
    }
    canvas._dragging = false;

    const geom = canvas._geom;
    if (!geom) return;
    if (dragMode === "select" && canvas._S) {
      const S = canvas._S;
      const xa = Math.min(from.x, p.x), xb = Math.max(from.x, p.x);
      const ya = Math.min(from.y, p.y), yb = Math.max(from.y, p.y);
      const picked = new Set();
      for (let i = 0; i < S.x.length; i++) {
        const px = geom.px(i), py = geom.py(i);
        if (px >= xa && px <= xb && py >= ya && py <= yb) picked.add(S.index ? S.index[i] : i);
      }
      selection = picked.size ? picked : null;
      repaintPlots();
      shell.dispatchEvent(new CustomEvent("dimtune:brush", { bubbles: true, detail: selection }));
      return;
    }
    const next = zoomDomain(geom, from.x, from.y, p.x, p.y, zoomPad);
    if (!next) return;
    zoom = next;
    repaintPlots();
  };
  canvas.addEventListener("pointerup", finish);
  canvas.addEventListener("pointercancel", () => {
    start = null; canvas._dragging = false; band.style.display = "none";
  });
  canvas.addEventListener("dblclick", resetZoom);
}

/** Shared hover: nearest point within a generous radius, never a pinpoint target. */
function attachHover(canvas, tip, S, rowsFor) {
  canvas.addEventListener("mousemove", (ev) => {
    const geom = canvas._geom;
    if (!geom || canvas._dragging) return;
    const rect = canvas.getBoundingClientRect();
    const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    let bi = -1, bd = 24 * 24;
    for (let i = 0; i < S.x.length; i++) {
      const dx = geom.px(i) - mx, dy = geom.py(i) - my, d = dx * dx + dy * dy;
      if (d < bd) { bd = d; bi = i; }
    }
    if (bi < 0) { tip.style.opacity = 0; return; }
    tip.innerHTML = '<div class="t-h">점 #' + (S.index ? S.index[bi] : bi) + "</div>" +
      rowsFor(bi).map((r) => '<div class="t-r"><span>' + esc(r[0]) + "</span><b>" + esc(r[1]) + "</b></div>").join("");
    tip.style.opacity = 1;
    tip.style.left = Math.min(Math.max(0, mx + 14), rect.width - tip.offsetWidth) + "px";
    tip.style.top = Math.min(Math.max(0, my - tip.offsetHeight - 10), rect.height - tip.offsetHeight) + "px";
  });
  canvas.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
}

/* State that must survive a re-render: switching candidate shouldn't yank the
   user back to "군집" when they were reading reliability. */
let mode = "cluster";
let coreCut = 0.5;
const mounted = { scatter: null, core: null };   /* {el, D} of the live plots */

/* ==========================================================================
   Panels
   ========================================================================== */
const P = {};

/* ---- 1. 추천 결과 ------------------------------------------------------- */
P.hero = function (el, D) {
  const C = colorsOf(D), b = D.best;
  const why = D.clusters_quality && D.clusters_quality.ari != null
    ? "보이는 덩어리와 실제 클래스의 일치도(ARI)는 " + f2(D.clusters_quality.ari) + " 입니다."
    : "레이블이 없어 군집 해석은 임베딩 구조만으로 이루어집니다.";
  const how = b.selected_by === "cql_policy" ? "CQL 정책이 선택"
                                             : "후보 " + D.candidates.length + "개 중 보상 최대";
  el.innerHTML =
    '<div class="hero">' +
      '<div><div style="font-size:12px;color:var(--text-muted)">의도 가중 보상 R</div>' +
      '<div class="figure">' + f3(b.reward) + '</div></div>' +
      '<div style="flex:1;min-width:240px">' +
        '<div class="badge"><span class="dot" style="background:' + C.method(b.method) + '"></span>' +
        esc(b.method.toUpperCase()) + '</div> ' +
        '<span style="font-size:13px;color:var(--text-secondary)">' + esc(paramText(b.params)) + '</span>' +
        '<div class="why" style="margin-top:8px">' + how + '. ' + why + '</div>' +
      '</div>' +
    '</div>';
};

P.tiles = function (el, D) {
  const T = D._tokens, m = D.best.metrics, w = (D.intent && D.intent.weights) || {};
  el.innerHTML = Object.keys(T.metric_labels).map((k) => {
    const v = m[k];
    const val = v == null
      ? '<div class="v na">해당 없음 (레이블 필요)</div>'
      : '<div class="v">' + f3(v) + '</div><div class="meter"><i style="width:' +
        (100 * v).toFixed(1) + '%"></i></div>';
    return '<div class="card tile"><div class="k">' + esc(T.metric_labels[k]) +
      ' · 가중치 ' + pct(w[k]) + '</div>' + val +
      '<div class="help">' + esc(T.metric_help[k]) + '</div></div>';
  }).join("");
};

P.weights = function (el, D) {
  const T = D._tokens, w = (D.intent && D.intent.weights) || {};
  const rows = Object.keys(T.metric_labels).map((k) => ({ name: T.metric_labels[k], v: w[k] || 0 }));
  const max = Math.max(0.001, ...rows.map((r) => r.v));
  el.innerHTML =
    '<p class="panel-title">의도 → 지표 가중치</p>' +
    '<p class="panel-note">' + esc(D.weights_note ||
      "LLM(또는 규칙 기반 폴백)이 산출한 w. 합은 1이며, 이 값이 보상 R을 정의합니다.") + '</p>' +
    rows.map((r) =>
      '<div class="frow" style="grid-template-columns:minmax(0,1fr) 200px 56px">' +
        '<span class="fname">' + esc(r.name) + '</span>' +
        '<span class="meter" style="margin:0"><i style="width:' + (100 * r.v / max).toFixed(1) + '%"></i></span>' +
        '<span class="fval">' + pct(r.v) + '</span></div>').join("");
};

/* ---- 2. 모델 비교 -------------------------------------------------------- */
function dotPanel(title, note, rows) {
  const live = rows.filter((r) => r.value != null);
  if (!live.length) {
    return '<div><p class="panel-title">' + esc(title) + '</p><p class="panel-note">' + esc(note) +
      '</p><p style="font-size:12.5px;color:var(--text-muted)">레이블이 없어 계산되지 않았습니다.</p></div>';
  }
  const vals = live.map((r) => r.value);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = Math.max((hi - lo) * 0.35, 0.01);
  lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
  const W = 300, L = 74, R = 44, rowH = 26, H = rows.length * rowH + 22;
  const x = (v) => L + (W - L - R) * (v - lo) / (hi - lo || 1);

  let s = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" height="' + H +
          '" role="img" aria-label="' + esc(title) + '">';
  [lo, hi].forEach((g) => {   /* recessive hairline grid: just the two bounds */
    s += '<line x1="' + x(g) + '" y1="6" x2="' + x(g) + '" y2="' + (H - 18) +
         '" stroke="var(--gridline)" stroke-width="1"/>';
  });
  rows.forEach((r, i) => {
    const cy = 14 + i * rowH;
    s += '<text x="0" y="' + (cy + 4) + '" font-size="11.5" fill="var(--text-secondary)">' + esc(r.name) + '</text>';
    if (r.value == null) {
      s += '<text x="' + (W - R + 6) + '" y="' + (cy + 4) + '" font-size="11.5" fill="var(--text-muted)">—</text>';
      return;
    }
    s += '<line x1="' + L + '" y1="' + cy + '" x2="' + x(r.value) + '" y2="' + cy +
         '" stroke="var(--gridline)" stroke-width="2" stroke-linecap="round"/>';
    s += '<circle cx="' + x(r.value) + '" cy="' + cy + '" r="5" fill="' + r.color +
         '" stroke="var(--surface-1)" stroke-width="2"/>';
    s += '<text x="' + (W - R + 6) + '" y="' + (cy + 4) + '" font-size="11.5" fill="var(--text-primary)" ' +
         'style="font-variant-numeric:tabular-nums">' + f3(r.value) + '</text>';
  });
  s += '<text x="' + L + '" y="' + (H - 4) + '" font-size="10.5" fill="var(--text-muted)" style="font-variant-numeric:tabular-nums">' + f2(lo) + '</text>';
  s += '<text x="' + (W - R) + '" y="' + (H - 4) + '" font-size="10.5" text-anchor="end" fill="var(--text-muted)" style="font-variant-numeric:tabular-nums">' + f2(hi) + '</text>';
  return '<div><p class="panel-title">' + esc(title) + '</p><p class="panel-note">' + esc(note) + '</p>' + s + "</svg></div>";
}

P.compare = function (el, D) {
  const T = D._tokens, C = colorsOf(D);
  const by = {};
  D.candidates.forEach((c) => { if (!by[c.method] || c.reward > by[c.method].reward) by[c.method] = c; });
  const best = Object.values(by).sort((a, b) => b.reward - a.reward);

  const panels = [dotPanel("의도 가중 보상 R", "최종 선택 기준. 축은 관측 범위로 잘려 있습니다.",
    best.map((c) => ({ name: c.method.toUpperCase(), value: c.reward, color: C.method(c.method) })))];
  Object.keys(T.metric_labels).forEach((k) => {
    panels.push(dotPanel(T.metric_labels[k], "기법별 최고 설정 기준.",
      best.map((c) => ({ name: c.method.toUpperCase(), value: c.metrics[k], color: C.method(c.method) }))));
  });

  const mk = Object.keys(T.metric_labels);
  const head = "<tr><th>기법</th><th>파라미터</th>" + mk.map((k) => "<th>" + esc(T.metric_labels[k]) + "</th>").join("") +
    "<th>보상 R</th><th>계산 시간(초)</th></tr>";
  const rows = D.candidates.slice().sort((a, b) => b.reward - a.reward).map((c) => {
    const isBest = c.method === D.best.method && paramText(c.params) === paramText(D.best.params);
    return '<tr class="' + (isBest ? "best" : "") + '">' +
      '<td><span class="swatch" style="background:' + C.method(c.method) + '"></span>' + esc(c.method) + "</td>" +
      "<td>" + esc(paramText(c.params)) + "</td>" +
      mk.map((k) => "<td>" + f3(c.metrics[k]) + "</td>").join("") +
      "<td>" + f3(c.reward) + "</td><td>" + f2(c.elapsed_sec) + "</td></tr>";
  }).join("");

  el.innerHTML =
    '<div class="legend">' + best.map((c) =>
      '<span><i class="dot" style="background:' + C.method(c.method) + '"></i>' + esc(c.method.toUpperCase()) + "</span>").join("") + "</div>" +
    '<div class="grid g3">' + panels.join("") + "</div>" +
    '<div class="controls" style="margin:16px 0 0"><button class="link" data-toggle="cmp-table">표로 보기</button></div>' +
    '<div class="tablewrap" id="cmp-table" hidden><table><thead>' + head + "</thead><tbody>" + rows + "</tbody></table></div>";
  wireToggles(el);
};

/* ---- 2b. 후보 썸네일 ----------------------------------------------------- */
P.thumbs = function (el, D, opts) {
  opts = opts || {};
  const C = colorsOf(D);
  const cur = D.showing || D.best;
  const same = (c) => c.method === cur.method && paramText(c.params) === paramText(cur.params);
  /* The thumbnail colour key is fixed for the whole session — same points,
     same colours, only the layout changes. That is what makes the row a
     comparison rather than N unrelated pictures. */
  const key = (D.candidates[0] && D.candidates[0].thumb && D.candidates[0].thumb.color_by) === "label"
    ? "실제 라벨" : "추천 임베딩의 군집";
  const note = "모든 썸네일이 <b>같은 점</b>을 그린 실제 2D 임베딩입니다 — 색(" + key +
    ")은 고정이고 배치만 달라집니다. 테두리 색은 기법입니다." +
    (D.interactive ? " <b>클릭하면 가운데 그림이 그 설정으로 바뀝니다.</b>" : "");

  const LAYOUT = { list: "thumblist", strip: "thumbstrip" };
  el.innerHTML =
    (opts.bare ? "" : '<p class="panel-title">후보별 임베딩 미리보기</p><p class="panel-note">' + note + "</p>") +
    '<div class="' + (LAYOUT[opts.layout] || "grid g4") + '">' +
    D.candidates.map((c, i) =>
      '<div class="thumbcell" data-idx="' + i + '"' + (same(c) ? ' aria-current="true"' : "") +
      (D.interactive ? ' role="button" tabindex="0"' : "") + '>' +
      '<canvas class="thumb" data-c="' + i + '" style="border:2px solid ' + C.method(c.method) + '"></canvas>' +
      '<div style="font-size:12px;margin-top:6px"><b>' + esc(c.method.toUpperCase()) + "</b> " +
      '<span style="color:var(--text-muted)">R=' + f3(c.reward) + "</span>" +
      (same(c) ? ' <span class="cur">· 보는 중</span>' : "") + "</div>" +
      '<div style="font-size:11.5px;color:var(--text-secondary)">' + esc(paramText(c.params)) + "</div></div>").join("") +
    "</div>";

  el.querySelectorAll("canvas.thumb").forEach((cv) => {
    const c = D.candidates[+cv.dataset.c];
    if (c.thumb) drawPoints(cv, c.thumb, c.thumb.cluster.map(C.cluster), { r: 1.6, pad: 8, alpha: 0.7 });
  });
  if (D.interactive) {
    el.querySelectorAll(".thumbcell").forEach((cell) => {
      const fire = () => el.dispatchEvent(new CustomEvent("dimtune:select",
        { bubbles: true, detail: D.candidates[+cell.dataset.idx] }));
      cell.addEventListener("click", fire);
      cell.addEventListener("keydown", (e) => {
        if (e.key === "Enter" || e.key === " ") { e.preventDefault(); fire(); }
      });
    });
  }
};

/* ---- 3. 탐색 효율 -------------------------------------------------------- */
P.curves = function (el, D) {
  if (!D.curves || !D.curves.series || !D.curves.series.length) return false;
  const T = D._tokens;
  const series = D.curves.series;
  const color = (n) => T.searcher_colors[n.toLowerCase()] || T.other;

  const W = 900, H = 340, L = 52, R = 132, Tp = 16, B = 42;
  const nmax = Math.max(...series.map((s) => s.values.length));
  const all = series.flatMap((s) => s.values);
  let lo = Math.min(...all), hi = Math.max(...all);
  const pad = Math.max((hi - lo) * 0.15, 0.005);
  lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
  const X = (i) => L + (W - L - R) * (i / Math.max(1, nmax - 1));
  const Yc = (v) => Tp + (H - Tp - B) * (1 - (v - lo) / (hi - lo || 1));

  let s = '<svg viewBox="0 0 ' + W + " " + H + '" width="100%" height="' + H + '" role="img" aria-label="탐색 곡선">';
  for (let t = 0; t <= 4; t++) {
    const v = lo + (hi - lo) * t / 4, y = Yc(v);
    s += '<line x1="' + L + '" y1="' + y + '" x2="' + (W - R) + '" y2="' + y + '" stroke="var(--gridline)" stroke-width="1"/>';
    s += '<text x="' + (L - 8) + '" y="' + (y + 4) + '" font-size="11" text-anchor="end" fill="var(--text-muted)" style="font-variant-numeric:tabular-nums">' + f2(v) + "</text>";
  }
  s += '<line x1="' + L + '" y1="' + (H - B) + '" x2="' + (W - R) + '" y2="' + (H - B) + '" stroke="var(--axis)" stroke-width="1"/>';
  for (let i = 0; i < nmax; i += Math.max(1, Math.ceil(nmax / 10))) {
    s += '<text x="' + X(i) + '" y="' + (H - B + 18) + '" font-size="11" text-anchor="middle" fill="var(--text-muted)">' + (i + 1) + "</text>";
  }
  s += '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 6) + '" font-size="11.5" text-anchor="middle" fill="var(--text-muted)">평가 예산(누적 평가 횟수)</text>';

  series.forEach((se) => {
    s += '<path d="' + se.values.map((v, i) => (i ? "L" : "M") + X(i) + " " + Yc(v)).join(" ") +
         '" fill="none" stroke="' + color(se.name) + '" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>';
    const last = se.values.length - 1;
    s += '<circle cx="' + X(last) + '" cy="' + Yc(se.values[last]) + '" r="4" fill="' + color(se.name) +
         '" stroke="var(--surface-1)" stroke-width="2"/>';
  });
  /* The point of this panel is that the curves *converge*, so endpoint labels
     collide by construction — push them apart, leader-line them back. */
  const ends = series.map((se) => {
    const last = se.values.length - 1, y = Yc(se.values[last]);
    return { name: se.label || se.name, color: color(se.name), v: se.values[last], y: y, ly: y };
  }).sort((a, b) => a.y - b.y);
  for (let i = 1; i < ends.length; i++) {
    if (ends[i].ly - ends[i - 1].ly < 17) ends[i].ly = ends[i - 1].ly + 17;
  }
  const lastX = X(nmax - 1);
  ends.forEach((e) => {
    if (Math.abs(e.ly - e.y) > 1) {
      s += '<path d="M' + (lastX + 4) + " " + e.y + " L" + (lastX + 9) + " " + e.ly +
           '" fill="none" stroke="' + e.color + '" stroke-width="1"/>';
    }
    s += '<text x="' + (lastX + 12) + '" y="' + (e.ly + 4) + '" font-size="12" fill="var(--text-primary)" font-weight="600">' +
         esc(e.name) + ' <tspan style="font-variant-numeric:tabular-nums">' + f3(e.v) + "</tspan></text>";
  });
  s += "</svg>";

  const head = "<tr><th>평가 횟수</th>" + series.map((x) => "<th>" + esc(x.label || x.name) + "</th>").join("") + "</tr>";
  let body = "";
  for (let i = 0; i < nmax; i++) {
    body += "<tr><td>" + (i + 1) + "</td>" +
      series.map((x) => "<td>" + f3(x.values[Math.min(i, x.values.length - 1)]) + "</td>").join("") + "</tr>";
  }
  el.innerHTML =
    '<div class="legend">' + series.map((x) =>
      '<span><i class="dot" style="background:' + color(x.name) + '"></i>' + esc(x.label || x.name) + "</span>").join("") + "</div>" +
    s +
    '<div class="controls" style="margin:16px 0 0"><button class="link" data-toggle="curve-table">표로 보기</button></div>' +
    '<div class="tablewrap" id="curve-table" hidden><table><thead>' + head + "</thead><tbody>" + body + "</tbody></table></div>";
  wireToggles(el);
  return true;
};

/* ---- 4a. 기본 산점도 ----------------------------------------------------- */
P.scatter = function (el, D) {
  mounted.scatter = { el: el, D: D };
  const C = colorsOf(D), S = D.scatter;
  if (mode === "label" && !S.label) mode = "cluster";
  syncZoomKey(D);

  el.innerHTML =
    '<div class="legend" data-slot="legend"></div>' +
    '<div class="scatter-shell"><canvas class="scatter" data-slot="canvas"></canvas>' +
    '<button class="zoomreset" data-slot="zr" type="button" hidden>전체 보기</button>' +
    '<div class="tooltip" data-slot="tip"></div></div>' +
    '<p class="axis-note" data-slot="note"></p>';

  const cv = el.querySelector("[data-slot=canvas]");
  const shell = el.querySelector(".scatter-shell");
  cv._S = S;
  cv._clickable = !!D.interactive;
  el.querySelector("[data-slot=zr]").addEventListener("click", resetZoom);
  attachZoom(shell, cv, el.querySelector("[data-slot=tip]"));
  attachHover(cv, el.querySelector("[data-slot=tip]"), S, (i) => {
    const rows = [["군집", "C" + S.cluster[i]]];
    if (S.label) rows.push(["실제 라벨", S.label[i]]);
    rows.push(["이웃 보존율", pct(S.reliability[i])]);
    if (S.core) rows.push(["군집 핵심도", f2(S.core[i])]);
    return rows;
  });

  function paint() {
    const colors = new Array(S.x.length);
    const LS = new Map((D.label_slots || []).slice(0, C.T.categorical.length).map((l, i) => [String(l), i]));
    for (let i = 0; i < S.x.length; i++) {
      if (mode === "cluster") colors[i] = C.cluster(S.cluster[i]);
      else if (mode === "label" && S.label) {
        const sl = LS.get(String(S.label[i]));
        colors[i] = sl == null ? C.T.other : C.T.categorical[sl];
      } else colors[i] = C.seq(S.reliability[i]);
    }
    const r0 = S.x.length > 2500 ? 2.0 : 3.0;
    const opt = { r: r0, alpha: 0.8, pad: 22, domain: zoom };
    if (selection) {
      /* selected points on top and solid, everything else pushed back */
      const on = (i) => selection.has(S.index ? S.index[i] : i);
      opt.order = S.x.map((_, i) => i).sort((a, b) => on(a) - on(b));
      opt.styleFor = (i) => (on(i) ? { r: r0 + 1.2, alpha: 0.95 } : { r: r0 - 0.6, alpha: 0.12 });
    }
    cv._geom = drawPoints(cv, S, colors, opt);
    if (mode === "cluster") { clusterHulls(cv, cv._geom, S, C); centroidLabels(cv, cv._geom, D, C); }
    el.querySelector("[data-slot=zr]").hidden = !zoom;

    const legend = el.querySelector("[data-slot=legend]"), note = el.querySelector("[data-slot=note]");
    if (mode === "cluster") {
      legend.innerHTML = D.clusters.map((c) =>
        '<span><i class="dot" style="background:' + C.cluster(c.id) + '"></i>C' + c.id +
        ' <span style="color:var(--text-muted)">' + c.size.toLocaleString() + "개</span></span>").join("");
      note.textContent = "덩어리 번호는 산점도 위에 직접 표기됩니다. 크기순으로 C0부터 매겨집니다.";
    } else if (mode === "label") {
      legend.innerHTML = (D.label_slots || []).map((l, i) =>
        '<span><i class="dot" style="background:' + C.T.categorical[i] + '"></i>' + esc(l) + "</span>").join("") +
        (D.label_other ? '<span><i class="dot" style="background:' + C.T.other + '"></i>기타 ' + D.label_other + "개 클래스</span>" : "");
      note.textContent = "색이 8칸을 넘지 않도록 빈도 상위 클래스만 색을 갖고 나머지는 회색(기타)으로 접힙니다. 개별 점의 실제 라벨은 마우스를 올리면 나옵니다.";
    } else {
      legend.innerHTML = '<span style="color:var(--text-secondary)">이웃 보존율 0</span>' +
        '<span class="ramp">' + C.T.sequential.map((c) => '<i style="background:' + c + '"></i>').join("") +
        '</span><span style="color:var(--text-secondary)">1</span>';
      note.textContent = "옅은 점일수록 원본에서의 이웃이 이 그림에서 유지되지 않은 점입니다 — 그 주변의 거리는 믿지 마세요.";
    }
    note.textContent += ZOOM_HINT;
  }
  cv._paint = paint;
  paint();
  observeResize(el, cv);
};

/* ---- 4b. 핵심–주변 산점도 ------------------------------------------------ */
P.corePlot = function (el, D) {
  mounted.core = { el: el, D: D };
  const C = colorsOf(D), S = D.scatter;
  if (!S.core) { el.innerHTML = '<p class="panel-note">핵심도 데이터가 없습니다.</p>'; return; }
  syncZoomKey(D);

  el.innerHTML =
    '<div class="legend" data-slot="legend"></div>' +
    '<div class="scatter-shell"><canvas class="scatter" data-slot="canvas"></canvas>' +
    '<button class="zoomreset" data-slot="zr" type="button" hidden>전체 보기</button>' +
    '<div class="tooltip" data-slot="tip"></div></div>' +
    '<p class="axis-note" data-slot="note"></p>';

  const cv = el.querySelector("[data-slot=canvas]");
  el.querySelector("[data-slot=zr]").addEventListener("click", resetZoom);
  attachZoom(el.querySelector(".scatter-shell"), cv, el.querySelector("[data-slot=tip]"));
  attachHover(cv, el.querySelector("[data-slot=tip]"), S, (i) => {
    const rows = [["군집", "C" + S.cluster[i]], ["군집 핵심도", f3(S.core[i])]];
    if (S.label) rows.push(["실제 라벨", S.label[i]]);
    rows.push(["판정", S.core[i] < coreCut ? "주변부" : "핵심"]);
    return rows;
  });

  function paint() {
    /* High-dimensional distances concentrate, so the raw core span is narrow.
       Stretch the encoding to the observed range — same honesty trick as the
       dot plots — and print the actual bounds in the caption. */
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < S.core.length; i++) {
      if (S.core[i] < lo) lo = S.core[i];
      if (S.core[i] > hi) hi = S.core[i];
    }
    const span = hi - lo || 1;
    const t = (i) => (S.core[i] - lo) / span;

    const colors = S.cluster.map(C.cluster);
    /* Faint marks first so the cluster cores end up on top, not buried. */
    const order = S.core.map((_, i) => i).sort((a, b) => S.core[a] - S.core[b]);
    cv._geom = drawPoints(cv, S, colors, {
      pad: 22, order: order, domain: zoom,
      styleFor: (i) => {
        const u = t(i);
        return S.core[i] < coreCut
          ? { r: 1.2 + 0.8 * u, alpha: 0.12 + 0.18 * u }    /* 주변부: 작고 투명하게 */
          : { r: 2.6 + 3.4 * u, alpha: 0.55 + 0.42 * u };   /* 핵심: 크고 선명하게 */
      },
    });
    centroidLabels(cv, cv._geom, D, C);
    el.querySelector("[data-slot=zr]").hidden = !zoom;

    let below = 0;
    for (let i = 0; i < S.core.length; i++) if (S.core[i] < coreCut) below++;
    el.querySelector("[data-slot=legend]").innerHTML =
      '<span><i class="dot" style="width:14px;height:14px;background:var(--text-muted)"></i>' +
      '핵심 (크고 선명)</span>' +
      '<span><i class="dot" style="width:5px;height:5px;background:var(--text-muted);opacity:.3"></i>' +
      '주변부 (작고 흐리게) · ' + below.toLocaleString() + "개 " +
      '<span style="color:var(--text-muted)">(' + pct(below / S.core.length) + ")</span></span>" +
      '<span style="color:var(--text-muted)">기준 ' + f2(coreCut) + " · 관측 범위 " +
      f2(lo) + "–" + f2(hi) + "</span>";
    el.querySelector("[data-slot=note]").textContent =
      "핵심도는 원본 " + D.dataset.d + "차원 공간에서 잰 값입니다 — 자기 군집 중심까지의 거리를 " +
      "가장 가까운 다른 군집 중심까지의 거리와 비교합니다. 그림 위에서는 덩어리 안에 있어도 " +
      "원본에서는 경계에 있는 점이 작고 흐리게 나타납니다." + ZOOM_HINT;
  }
  cv._paint = paint;
  paint();
  observeResize(el, cv);
};

/* ---- 4c. 군집 카드 / 표 -------------------------------------------------- */
P.clusterCards = function (el, D) {
  const C = colorsOf(D);
  const maxEff = Math.max(0.5, ...D.clusters.flatMap((c) => c.top_features.map((f) => Math.abs(f.effect))));
  el.innerHTML = D.clusters.map((c) => {
    const meta = [
      c.size.toLocaleString() + "개 (" + pct(c.share) + ")",
      c.purity != null ? "주 클래스 " + esc(c.dominant_label) + " · 순도 " + pct(c.purity) : null,
      "이웃 보존율 " + pct(c.reliability),
      c.core != null ? "평균 핵심도 " + f2(c.core) : null,
    ].filter(Boolean).join(" · ");
    const feats = c.top_features.map((f) => {
      const w = Math.min(50, 50 * Math.abs(f.effect) / maxEff), up = f.effect >= 0;
      return '<div class="frow"><span class="fname" title="' + esc(f.name) + '">' + esc(f.name) + "</span>" +
        '<span class="divbar"><u></u><i style="' + (up ? "left:50%;" : "right:50%;") + "width:" +
        w.toFixed(1) + "%;background:" + (up ? C.T.diverging.high : C.T.diverging.low) + '"></i></span>' +
        '<span class="fval">' + (up ? "+" : "") + f2(f.effect) + "</span></div>";
    }).join("");
    return '<div class="ccard"><h3><span class="dot" style="background:' + C.cluster(c.id) + '"></span>군집 C' + c.id +
      '<span class="chip">실루엣 ' + f2(c.silhouette) + "</span></h3>" +
      '<div class="meta">' + meta + "</div>" +
      '<div style="font-size:12px;color:var(--text-muted);margin-bottom:4px">이 군집을 만드는 변수 (전체 평균 대비 표준편차 단위)</div>' +
      feats + "</div>";
  }).join("");
};

P.clusterTable = function (el, D) {
  const C = colorsOf(D);
  const hasLab = D.clusters.some((c) => c.purity != null);
  const head = "<tr><th>군집</th><th>크기</th><th>비중</th>" + (hasLab ? "<th>주 클래스</th><th>순도</th>" : "") +
    "<th>실루엣</th><th>이웃 보존율</th><th>평균 핵심도</th><th>주변부 비율</th>" +
    '<th style="text-align:left">대표 변수</th></tr>';
  const body = D.clusters.map((c) =>
    '<tr><td><span class="swatch" style="background:' + C.cluster(c.id) + '"></span>C' + c.id +
    "</td><td>" + c.size + "</td><td>" + pct(c.share) + "</td>" +
    (hasLab ? "<td>" + esc(c.dominant_label) + "</td><td>" + pct(c.purity) + "</td>" : "") +
    "<td>" + f2(c.silhouette) + "</td><td>" + pct(c.reliability) + "</td>" +
    "<td>" + f2(c.core) + "</td><td>" + pct(c.periphery_share) + '</td><td style="text-align:left">' +
    esc(c.top_features.slice(0, 3).map((f) => f.name + (f.effect >= 0 ? " ↑" : " ↓")).join(", ")) + "</td></tr>").join("");
  el.innerHTML = '<p class="panel-title">군집 요약 표</p>' +
    '<p class="panel-note">위 카드·그림과 같은 값입니다. 색 없이도 전부 읽을 수 있는 대체 뷰입니다.</p>' +
    '<div class="tablewrap"><table><thead>' + head + "</thead><tbody>" + body + "</tbody></table></div>";
};

/* ---- 5. 데이터 분석 ------------------------------------------------------ */
P.dataset = function (el, D) {
  const T = D._tokens, ds = D.dataset, q = D.clusters_quality || {};
  const tiles = [
    ["샘플 수", ds.n.toLocaleString(), "전처리 후(최대 5,000개 층화 표본)"],
    ["원본 차원", ds.d.toLocaleString(), ds.d + "차원 → 2차원 (" + Math.round(ds.d / 2) + "배 압축)"],
    ["95% 분산 차원", ds.intrinsic_dim_95, "선형 성분 기준 실질 차원. 2에 가까우면 PCA로 충분합니다."],
    ["군집–클래스 일치도", q.ari != null ? f2(q.ari) : "—", "ARI. 1이면 보이는 덩어리가 곧 클래스입니다."],
  ];
  const cc = ds.class_counts;
  const dist = cc && cc.length
    ? '<p class="panel-title">클래스 분포</p><p class="panel-note">불균형이 크면 kNN 정확도가 실제보다 높게 보일 수 있습니다 (최대/최소 = ' +
      f2(ds.imbalance) + ").</p>" +
      (function () {
        const max = Math.max(...cc.map((r) => r[1]));
        return cc.map((r) =>
          '<div class="frow" style="grid-template-columns:minmax(0,1fr) 220px 64px">' +
          '<span class="fname">클래스 ' + esc(r[0]) + "</span>" +
          '<span class="meter" style="margin:0"><i style="width:' + (100 * r[1] / max).toFixed(1) + '%"></i></span>' +
          '<span class="fval">' + r[1].toLocaleString() + "</span></div>").join("");
      })()
    : '<p class="panel-title">클래스 분포</p><p class="panel-note">레이블이 없는 데이터입니다. kNN 정확도는 계산되지 않고, 그 가중치는 나머지 지표로 재분배됩니다.</p>';

  el.innerHTML =
    '<div class="grid g4">' + tiles.map((t) =>
      '<div class="card tile"><div class="k">' + esc(t[0]) + '</div><div class="v">' + esc(t[1]) +
      '</div><div class="help">' + esc(t[2]) + "</div></div>").join("") + "</div>" +
    '<div class="grid g2" style="margin-top:16px"><div class="card">' + dist + "</div>" +
    '<div class="card"><p class="panel-title">지표 읽는 법</p>' +
    Object.keys(T.metric_labels).map((k) =>
      '<div style="margin-top:10px"><div style="font-size:13px;font-weight:600">' + esc(T.metric_labels[k]) + "</div>" +
      '<div style="font-size:12.5px;color:var(--text-secondary)">' + esc(T.metric_help[k]) + "</div></div>").join("") +
    "</div></div>";
};

/** The two standing warnings, if the numbers earn them. */
P.warnings = function (el, D) {
  const q = D.clusters_quality || {};
  let html = "";
  if (q.low_reliability_share > 0.25) {
    html += '<div class="warnbox"><b>주의</b> 전체 점의 ' + pct(q.low_reliability_share) +
      '가 원본 이웃의 절반 이상을 잃었습니다. 이 그림에서 덩어리 사이의 거리는 해석하지 마세요 — ' +
      '&ldquo;이웃 보존율&rdquo; 색 기준으로 어디가 왜곡됐는지 먼저 확인하세요.</div>';
  }
  if (q.periphery_share > 0.3) {
    html += '<div class="warnbox"><b>주의</b> 전체 점의 ' + pct(q.periphery_share) +
      '가 원본 공간에서 자기 군집보다 다른 군집 중심에 더 가깝습니다. 눈에 보이는 덩어리가 ' +
      '원본 구조와 잘 맞지 않는다는 뜻입니다 — 핵심–주변 보기로 어느 점들인지 확인하세요.</div>';
  }
  el.innerHTML = html;
  return !!html;
};

/* ---- controls the studio hosts in its right panel ----------------------- */
P.colorModes = function (el, D) {
  const opts = [["cluster", "군집"], ["label", "실제 라벨"], ["reliability", "이웃 보존율"]];
  el.innerHTML = opts.map(([m, label]) =>
    '<button class="seg" data-mode="' + m + '" aria-pressed="' + (m === mode) + '"' +
    (m === "label" && !D.scatter.label ? " disabled title=\"레이블이 없는 데이터입니다\"" : "") +
    ">" + label + "</button>").join("");
  el.querySelectorAll("[data-mode]").forEach((b) =>
    b.addEventListener("click", () => setMode(b.dataset.mode)));
};

/* ------------------------------------------------------------------ utils */
function wireToggles(root) {
  root.querySelectorAll("[data-toggle]").forEach((b) => {
    b.addEventListener("click", () => {
      const t = root.querySelector("#" + b.dataset.toggle);
      t.hidden = !t.hidden;
      b.textContent = t.hidden ? "표로 보기" : "표 접기";
    });
  });
}

/** Repaint a canvas when its box changes — the app shell resizes columns. */
function observeResize(el, cv) {
  if (cv._ro) cv._ro.disconnect();
  let raf;
  cv._ro = new ResizeObserver(() => {
    cancelAnimationFrame(raf);
    raf = requestAnimationFrame(() => { if (cv.isConnected) cv._paint(); });
  });
  cv._ro.observe(el);
}

function setMode(m) {
  mode = m;
  if (mounted.scatter && mounted.scatter.el.isConnected) P.scatter(mounted.scatter.el, mounted.scatter.D);
  document.querySelectorAll("[data-mode]").forEach((b) =>
    b.setAttribute("aria-pressed", String(b.dataset.mode === mode)));
}

function setCoreCut(v) {
  coreCut = +v;
  if (mounted.core && mounted.core.el.isConnected) {
    const cv = mounted.core.el.querySelector("[data-slot=canvas]");
    if (cv && cv._paint) cv._paint();
  }
}

/* ==========================================================================
   The one-column stack (static report)
   ========================================================================== */
const SKELETON = `
  <section>
    <h2>추천 결과</h2>
    <p class="lede">자연어 의도를 지표 가중치로 바꾼 뒤, 가중 보상 R이 가장 높은 (기법 · 파라미터) 조합을 고른 결과입니다.</p>
    <div class="card" id="p-hero"></div>
    <div class="grid g4" id="p-tiles" style="margin-top:16px"></div>
    <div class="card" id="p-weights" style="margin-top:16px"></div>
  </section>
  <section>
    <h2>모델 비교</h2>
    <p class="lede">같은 데이터에 대해 후보 조합들이 각 품질 지표에서 어떻게 갈리는지 봅니다.
      기법마다 자기 색을 계속 유지하므로, 아래 점 그래프 · 썸네일 · 표에서 같은 색은 항상 같은 기법입니다.</p>
    <div class="card" id="p-compare"></div>
    <div class="card" id="p-thumbs" style="margin-top:16px"></div>
  </section>
  <section id="s-curves" hidden>
    <h2>탐색 효율</h2>
    <p class="lede">같은 평가 예산에서 각 탐색 방식이 도달한 최고 보상(best-so-far)입니다. 학습에 쓰지 않은 데이터셋에서 RL 정책이 몇 스텝 만에 좋은 설정에 도달하는지가 핵심입니다.</p>
    <div class="card" id="p-curves"></div>
  </section>
  <section>
    <h2>군집 설명</h2>
    <p class="lede">추천된 임베딩 위에서 눈에 보이는 덩어리를 찾아, 그 덩어리가 <em>원본 어떤 변수 때문에</em> 생겼는지,
      그리고 <em>그 위치를 믿어도 되는지</em>를 함께 보여줍니다.</p>
    <div class="card">
      <div class="controls" role="group" aria-label="색 기준">
        <span style="font-size:12.5px;color:var(--text-muted);margin-right:4px">색 기준</span>
        <span id="p-modes" style="display:contents"></span>
      </div>
      <div id="p-scatter"></div>
    </div>
    <div class="card" style="margin-top:16px">
      <p class="panel-title">핵심–주변 보기</p>
      <p class="panel-note">같은 임베딩을, 원본 공간 기준 <b>군집 핵심도</b>로 크기와 투명도를 준 그림입니다.
        군집의 중심이 되는 점은 크고 선명하게, 원본에서 군집을 벗어나는 점은 작고 흐리게 나타납니다.</p>
      <div id="p-core"></div>
    </div>
    <div class="grid g2" id="p-cards" style="margin-top:16px"></div>
    <div class="card" id="p-ctable" style="margin-top:16px"></div>
    <div id="p-warn"></div>
  </section>
  <section>
    <h2>데이터 분석</h2>
    <p class="lede">이 결과를 어디까지 믿을지 판단하는 데 필요한 데이터 자체의 성질입니다.</p>
    <div id="p-dataset"></div>
  </section>
`;

function render(root, D) {
  root.innerHTML = SKELETON;
  root.classList.toggle("viz-interactive", !!D.interactive);
  const q = (id) => root.querySelector("#" + id);

  P.hero(q("p-hero"), D);
  P.tiles(q("p-tiles"), D);
  P.weights(q("p-weights"), D);
  P.compare(q("p-compare"), D);
  P.thumbs(q("p-thumbs"), D);
  if (P.curves(q("p-curves"), D)) q("s-curves").hidden = false;
  P.colorModes(q("p-modes"), D);
  P.scatter(q("p-scatter"), D);
  P.corePlot(q("p-core"), D);
  P.clusterCards(q("p-cards"), D);
  P.clusterTable(q("p-ctable"), D);
  P.warnings(q("p-warn"), D);
  P.dataset(q("p-dataset"), D);
}

return {
  render: render, panels: P,
  setMode: setMode, getMode: () => mode,
  setCoreCut: setCoreCut, getCoreCut: () => coreCut,
  setZoomPad: setZoomPad, getZoomPad: () => zoomPad,
  resetZoom: resetZoom, isZoomed: () => !!zoom,
  setDragMode: (m) => { dragMode = m === "select" ? "select" : "zoom"; },
  getDragMode: () => dragMode,
  getSelection: () => selection,
  clearSelection: () => { selection = null; repaintPlots(); },
  reward: reward, summary: summary, paramText: paramText,
  /* exported for tests/test_zoom_math.js — not part of the page API */
  _fitTransform: fitTransform, _zoomDomain: zoomDomain,
};
})();
