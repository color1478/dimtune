/* DimTune 결과 패널 — 렌더링 계층. 리포트(render)와 스튜디오(panels.*)가 공유한다.
 *
 *   render(rootEl, data)      전체 스택을 한 열로
 *   panels.<name>(el, data)   패널 하나를 엘리먼트 하나에
 *   setMode(m) / setCoreCut(v)  색 기준 / 핵심–주변 기준, 제자리 재렌더
 *   reward(metrics, w)        metrics.weighted_reward의 JS 쌍둥이
 *
 * data.interactive가 true면 후보 썸네일이 버튼이 되고, 클릭 시 해당 후보를
 * 담은 `dimtune:select` CustomEvent를 발생시킨다.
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

/* dimtune.metrics.weighted_reward의 JS 쌍둥이. 계산 불가 지표(레이블 없을 때의
   knn_accuracy)의 가중치는 버리지 않고 재분배한다. 스튜디오가 서버를 거치지 않고
   재채점하므로 양쪽 식이 반드시 일치해야 한다. */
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

/* ---- 표 셀 안의 막대 ----------------------------------------------------
   수치는 1.0 근처에 몰려 있어서 0부터 그리면 모든 칸이 꽉 찬 블록이 된다.
   열의 관측 범위로 눈금을 잡고(최솟값도 10%는 남긴다) 머리글에 범위를 적는다. */
function colScale(values) {
  const vs = values.filter((v) => v != null && isFinite(v));
  if (!vs.length) return null;
  let lo = Math.min(...vs), hi = Math.max(...vs);
  if (hi - lo < 1e-9) { lo -= 0.005; hi += 0.005; }
  return { lo: lo, hi: hi, at: (v) => 0.1 + 0.9 * (v - lo) / (hi - lo) };
}

/** 숫자 + 그 아래 막대로 채운 <td>. */
function barTd(v, sc, color, fmt) {
  if (v == null) return '<td class="numcell"><span class="nv">—</span></td>';
  const w = sc ? Math.max(0, Math.min(1, sc.at(v))) : 0;
  return '<td class="numcell"><span class="nv">' + (fmt || f3)(v) + "</span>" +
    '<span class="nb"><i style="width:' + (100 * w).toFixed(1) + "%;background:" +
    (color || "var(--series-1)") + '"></i></span></td>';
}

/** 머리글에 그 열의 막대 눈금을 덧붙인다 — 셀과 같은 서식으로. */
function scaleHead(label, sc, fmt) {
  const f = fmt || f2;
  return "<th>" + esc(label) +
    (sc ? '<small class="colrange">' + f(sc.lo) + "–" + f(sc.hi) + "</small>" : "") + "</th>";
}

/* ------------------------------------------------------------------ shared */
function colorsOf(D) {
  const T = D._tokens;
  return {
    T: T,
    method: (m) => T.method_colors[m] || T.other,
    /* -1은 기타 슬롯 — 양끝을 막고 절대 순환시키지 않는다. */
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

/* ---- 확대/축소 -------------------------------------------------------
   도메인은 플롯별이 아니라 모듈 상태 — 기본 <-> 핵심–주변을 바꿔도 같은 부분을
   계속 본다. 표시 설정이 바뀌면 초기화한다(t-SNE의 사각형은 PCA에서 무의미). */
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

const ZOOM_HINT = " · 드래그 확대 / 더블클릭 복원";

function resetZoom() {
  if (!zoom) return;
  zoom = null;
  repaintPlots();
}

/** 표시 설정이 바뀌면 확대를 버린다. */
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

/** 산점도 캔버스에 박스 확대 + 더블클릭 초기화를 연결한다. */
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
          detail: bi < 0 ? null : { id: S.cluster[bi], point: bi, x: p.x, y: p.y } }));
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
    /* 커서가 아니라 집힌 점 옆에 붙인다 — 반경 24px 안에서 집으므로 커서에
       맞추면 설명이 가리키는 점에서 떨어져 보인다. 오른쪽에 자리가 없으면
       점의 왼쪽으로 넘긴다. */
    const px = geom.px(bi), py = geom.py(bi), gap = 12;
    const tw = tip.offsetWidth;
    const left = (px + gap + tw > rect.width) ? px - gap - tw : px + gap;
    tip.style.left = Math.max(0, Math.min(left, rect.width - tw)) + "px";
    const th = tip.offsetHeight;
    tip.style.top = Math.max(0, Math.min(py - th / 2, rect.height - th)) + "px";
  });
  canvas.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
}

/* 재렌더를 넘어 유지되는 상태 — 후보를 바꿔도 색 기준은 그대로. */
let mode = "cluster";
let coreCut = 0.5;
const mounted = { scatter: null, core: null };   /* {el, D} of the live plots */

/* ==========================================================================
   Panels
   ========================================================================== */
const P = {};

/* ---- 추천 결과 --------------------------------------------------------- */
P.hero = function (el, D) {
  const C = colorsOf(D), b = D.best;
  const why = D.clusters_quality && D.clusters_quality.ari != null
    ? "군집–클래스 일치도(ARI) " + f2(D.clusters_quality.ari)
    : "레이블 없음";
  const how = b.selected_by === "cql_policy" ? "CQL 정책 선택"
                                             : "후보 " + D.candidates.length + "개 중 보상 최대";
  el.innerHTML =
    '<div class="hero">' +
      '<div><div style="font-size:12px;color:var(--text-muted)">의도 가중 보상 R</div>' +
      '<div class="figure">' + f3(b.reward) + '</div></div>' +
      '<div style="flex:1;min-width:240px">' +
        '<div class="badge"><span class="dot" style="background:' + C.method(b.method) + '"></span>' +
        esc(b.method.toUpperCase()) + '</div> ' +
        '<span style="font-size:13px;color:var(--text-secondary)">' + esc(paramText(b.params)) + '</span>' +
        '<div class="why" style="margin-top:8px">' + how + ' · ' + why + '</div>' +
      '</div>' +
    '</div>';
};

P.tiles = function (el, D) {
  const T = D._tokens, m = D.best.metrics, w = (D.intent && D.intent.weights) || {};
  el.innerHTML = Object.keys(T.metric_labels).map((k) => {
    const v = m[k];
    const val = v == null
      ? '<div class="v na">레이블 필요</div>'
      : '<div class="v">' + f3(v) + '</div><div class="meter"><i style="width:' +
        (100 * v).toFixed(1) + '%"></i></div>';
    return '<div class="card tile"><div class="k">' + esc(T.metric_labels[k]) +
      ' · w ' + pct(w[k]) + '</div>' + val +
      '<div class="help">' + esc(T.metric_help[k]) + '</div></div>';
  }).join("");
};

/* ---- 모델 비교 --------------------------------------------------------- */
function dotPanel(title, note, rows) {
  const live = rows.filter((r) => r.value != null);
  if (!live.length) {
    return '<div><p class="panel-title">' + esc(title) + '</p><p class="panel-note">' + esc(note) +
      '</p><p style="font-size:12.5px;color:var(--text-muted)">레이블 없음</p></div>';
  }
  const vals = live.map((r) => r.value);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = Math.max((hi - lo) * 0.35, 0.01);
  lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
  const W = 300, L = 74, R = 44, rowH = 26, H = rows.length * rowH + 22;
  const x = (v) => L + (W - L - R) * (v - lo) / (hi - lo || 1);

  let s = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" height="' + H +
          '" role="img" aria-label="' + esc(title) + '">';
  [lo, hi].forEach((g) => {   /* 경계 두 줄만 */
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

  const panels = [dotPanel("의도 가중 보상 R", "선택 기준 · 축은 관측 범위",
    best.map((c) => ({ name: c.method.toUpperCase(), value: c.reward, color: C.method(c.method) })))];
  Object.keys(T.metric_labels).forEach((k) => {
    panels.push(dotPanel(T.metric_labels[k], "기법별 최고 설정",
      best.map((c) => ({ name: c.method.toUpperCase(), value: c.metrics[k], color: C.method(c.method) }))));
  });

  const mk = Object.keys(T.metric_labels);
  const scales = {
    reward: colScale(D.candidates.map((c) => c.reward)),
    elapsed_sec: colScale(D.candidates.map((c) => c.elapsed_sec)),
  };
  mk.forEach((k) => { scales[k] = colScale(D.candidates.map((c) => c.metrics[k])); });

  const head = "<tr><th>기법</th><th>파라미터</th>" +
    mk.map((k) => scaleHead(T.metric_labels[k], scales[k])).join("") +
    scaleHead("보상 R", scales.reward) + scaleHead("계산 시간(초)", scales.elapsed_sec) + "</tr>";
  const rows = D.candidates.slice().sort((a, b) => b.reward - a.reward).map((c) => {
    const isBest = c.method === D.best.method && paramText(c.params) === paramText(D.best.params);
    const mc = C.method(c.method);
    return '<tr class="' + (isBest ? "best" : "") + '">' +
      '<td><span class="swatch" style="background:' + mc + '"></span>' + esc(c.method) + "</td>" +
      "<td>" + esc(paramText(c.params)) + "</td>" +
      mk.map((k) => barTd(c.metrics[k], scales[k], mc)).join("") +
      barTd(c.reward, scales.reward, mc) +
      barTd(c.elapsed_sec, scales.elapsed_sec, "var(--other)", f2) + "</tr>";
  }).join("");

  el.innerHTML =
    '<div class="legend">' + best.map((c) =>
      '<span><i class="dot" style="background:' + C.method(c.method) + '"></i>' + esc(c.method.toUpperCase()) + "</span>").join("") + "</div>" +
    '<div class="grid g3">' + panels.join("") + "</div>" +
    '<div class="controls" style="margin:16px 0 0"><button class="link" data-toggle="cmp-table">표로 보기</button></div>' +
    '<div class="tablewrap" id="cmp-table" hidden><table><thead>' + head + "</thead><tbody>" + rows + "</tbody></table></div>";
  wireToggles(el);
};

/* ---- 후보 썸네일 ------------------------------------------------------- */
P.thumbs = function (el, D, opts) {
  opts = opts || {};
  const C = colorsOf(D);
  const cur = D.showing || D.best;
  const same = (c) => c.method === cur.method && paramText(c.params) === paramText(cur.params);
  /* 색 기준은 세션 내내 고정 — 같은 점, 같은 색, 배치만 다르다. */
  const key = (D.candidates[0] && D.candidates[0].thumb && D.candidates[0].thumb.color_by) === "label"
    ? "실제 라벨" : "군집";
  const note = "색 = " + key + " (고정) · 테두리 = 기법" +
    (D.interactive ? " · 클릭하면 큰 그림이 바뀝니다" : "");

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
      note.textContent = "번호는 크기순(C0부터), 산점도 위에 직접 표기";
    } else if (mode === "label") {
      legend.innerHTML = (D.label_slots || []).map((l, i) =>
        '<span><i class="dot" style="background:' + C.T.categorical[i] + '"></i>' + esc(l) + "</span>").join("") +
        (D.label_other ? '<span><i class="dot" style="background:' + C.T.other + '"></i>기타 ' + D.label_other + "개 클래스</span>" : "");
      note.textContent = "상위 8개 클래스만 색, 나머지는 기타(회색)";
    } else {
      legend.innerHTML = '<span style="color:var(--text-secondary)">이웃 보존율 0</span>' +
        '<span class="ramp">' + C.T.sequential.map((c) => '<i style="background:' + c + '"></i>').join("") +
        '</span><span style="color:var(--text-secondary)">1</span>';
      note.textContent = "옅은 점 주변의 거리는 신뢰할 수 없음";
    }
    note.textContent += " · 드래그 확대 / 더블클릭 복원";
  }
  cv._paint = paint;
  paint();
  observeResize(el, cv);
};

/* ---- 핵심–주변 산점도 -------------------------------------------------- */
P.corePlot = function (el, D) {
  mounted.core = { el: el, D: D };
  const C = colorsOf(D), S = D.scatter;
  if (!S.core) { el.innerHTML = '<p class="panel-note">핵심도 없음</p>'; return; }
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
    /* 고차원 거리는 좁은 범위에 몰린다 — 관측 범위로 늘려 쓰고 경계를 캡션에 적는다. */
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < S.core.length; i++) {
      if (S.core[i] < lo) lo = S.core[i];
      if (S.core[i] > hi) hi = S.core[i];
    }
    const span = hi - lo || 1;
    const t = (i) => (S.core[i] - lo) / span;

    const colors = S.cluster.map(C.cluster);
    /* 흐린 점부터 그려서 핵심이 위에 오게 한다. */
    const order = S.core.map((_, i) => i).sort((a, b) => S.core[a] - S.core[b]);
    cv._geom = drawPoints(cv, S, colors, {
      pad: 22, order: order, domain: zoom,
      styleFor: (i) => {
        const u = t(i);
        return S.core[i] < coreCut
          ? { r: 1.2 + 0.8 * u, alpha: 0.12 + 0.18 * u }    /* 주변부 */
          : { r: 2.6 + 3.4 * u, alpha: 0.55 + 0.42 * u };   /* 핵심 */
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
      "핵심도 = 원본 " + D.dataset.d + "차원에서 자기 군집 중심 대비 가장 가까운 다른 중심까지의 거리" +
      " · 드래그 확대 / 더블클릭 복원";
  }
  cv._paint = paint;
  paint();
  observeResize(el, cv);
};

/* ---- 군집 카드 / 표 ---------------------------------------------------- */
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
      '<div style="font-size:12px;color:var(--text-muted);margin-bottom:4px">대표 변수 (전체 평균 대비 σ)</div>' +
      feats + "</div>";
  }).join("");
};

P.clusterTable = function (el, D) {
  const C = colorsOf(D);
  const hasLab = D.clusters.some((c) => c.purity != null);
  const col = (get) => colScale(D.clusters.map(get));
  const sc = {
    size: col((c) => c.size),
    purity: col((c) => c.purity),
    silhouette: col((c) => c.silhouette),
    reliability: col((c) => c.reliability),
    core: col((c) => c.core),
    periphery: col((c) => c.periphery_share),
  };
  const P1 = (v) => pct(v);

  const N0 = (v) => Math.round(v).toLocaleString();
  const head = "<tr><th>군집</th>" + scaleHead("크기", sc.size, N0) + "<th>비중</th>" +
    (hasLab ? "<th>주 클래스</th>" + scaleHead("순도", sc.purity, P1) : "") +
    scaleHead("실루엣", sc.silhouette) + scaleHead("이웃 보존율", sc.reliability, P1) +
    scaleHead("평균 핵심도", sc.core) + scaleHead("주변부 비율", sc.periphery, P1) +
    '<th style="text-align:left">대표 변수</th></tr>';
  const body = D.clusters.map((c) => {
    const cc = C.cluster(c.id);
    return '<tr><td><span class="swatch" style="background:' + cc + '"></span>C' + c.id + "</td>" +
      barTd(c.size, sc.size, cc, (v) => v.toLocaleString()) +
      "<td>" + pct(c.share) + "</td>" +
      (hasLab ? "<td>" + esc(c.dominant_label) + "</td>" + barTd(c.purity, sc.purity, cc, P1) : "") +
      barTd(c.silhouette, sc.silhouette, cc, f2) +
      barTd(c.reliability, sc.reliability, cc, P1) +
      barTd(c.core, sc.core, cc, f2) +
      barTd(c.periphery_share, sc.periphery, cc, P1) +
      '<td style="text-align:left">' +
      esc(c.top_features.slice(0, 3).map((f) => f.name + (f.effect >= 0 ? " ↑" : " ↓")).join(", ")) +
      "</td></tr>";
  }).join("");
  el.innerHTML = '<p class="panel-title">군집 요약 표</p>' +
    '<div class="tablewrap"><table><thead>' + head + "</thead><tbody>" + body + "</tbody></table></div>";
};

/* ---- 데이터 분석 ------------------------------------------------------- */
P.dataset = function (el, D) {
  const ds = D.dataset, q = D.clusters_quality || {};
  const tiles = [
    ["샘플 수", ds.n.toLocaleString(), "전처리 후 · 최대 5,000개 층화 표본"],
    ["원본 차원", ds.d.toLocaleString(), ds.d + "차원 → 2차원"],
    ["95% 분산 차원", ds.intrinsic_dim_95, "2에 가까우면 PCA로 충분"],
    ["군집–클래스 일치도", q.ari != null ? f2(q.ari) : "—", "ARI · 1이면 군집 = 클래스"],
  ];
  const cc = ds.class_counts;
  const dist = cc && cc.length
    ? '<p class="panel-title">클래스 분포</p><p class="panel-note">불균형 ' +
      f2(ds.imbalance) + "배 — 클 수록 kNN 정확도가 과대평가된다.</p>" +
      (function () {
        const max = Math.max(...cc.map((r) => r[1]));
        return cc.map((r) =>
          '<div class="frow" style="grid-template-columns:minmax(0,1fr) 220px 64px">' +
          '<span class="fname">클래스 ' + esc(r[0]) + "</span>" +
          '<span class="meter" style="margin:0"><i style="width:' + (100 * r[1] / max).toFixed(1) + '%"></i></span>' +
          '<span class="fval">' + r[1].toLocaleString() + "</span></div>").join("");
      })()
    : '<p class="panel-title">클래스 분포</p><p class="panel-note">레이블 없음 — kNN 가중치는 나머지 지표로 재분배된다.</p>';

  el.innerHTML =
    '<div class="grid g4">' + tiles.map((t) =>
      '<div class="card tile"><div class="k">' + esc(t[0]) + '</div><div class="v">' + esc(t[1]) +
      '</div><div class="help">' + esc(t[2]) + "</div></div>").join("") + "</div>" +
    '<div class="card" style="margin-top:16px">' + dist + "</div>";
};

/** 수치가 기준을 넘을 때만 나오는 경고. */
P.warnings = function (el, D) {
  const q = D.clusters_quality || {};
  let html = "";
  if (q.low_reliability_share > 0.25) {
    html += '<div class="warnbox"><b>주의</b> 전체 점의 ' + pct(q.low_reliability_share) +
      '가 원본 이웃의 절반 이상을 잃었습니다. 군집 사이의 거리는 해석하지 마세요.</div>';
  }
  if (q.periphery_share > 0.3) {
    html += '<div class="warnbox"><b>주의</b> 전체 점의 ' + pct(q.periphery_share) +
      '가 원본에서 다른 군집 중심에 더 가깝습니다. 핵심–주변 보기로 확인하세요.</div>';
  }
  el.innerHTML = html;
  return !!html;
};

/* ---- 스튜디오가 직접 배치하는 컨트롤 --------------------------------- */
P.colorModes = function (el, D) {
  const opts = [["cluster", "군집"], ["label", "실제 라벨"], ["reliability", "이웃 보존율"]];
  el.innerHTML = opts.map(([m, label]) =>
    '<button class="seg" data-mode="' + m + '" aria-pressed="' + (m === mode) + '"' +
    (m === "label" && !D.scatter.label ? " disabled title=\"레이블 없음\"" : "") +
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

/** 박스 크기가 바뀌면 다시 그린다. */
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
   한 열 스택 (정적 리포트)
   ========================================================================== */
const SKELETON = `
  <section>
    <h2>추천 결과</h2>
    <p class="lede">의도를 지표 가중치로 바꾼 뒤 가중 보상 R이 가장 높은 조합.</p>
    <div class="card" id="p-hero"></div>
    <div class="grid g4" id="p-tiles" style="margin-top:16px"></div>
  </section>
  <section>
    <h2>모델 비교</h2>
    <p class="lede">후보 조합별 지표. 같은 색은 끝까지 같은 기법이다.</p>
    <div class="card" id="p-compare"></div>
    <div class="card" id="p-thumbs" style="margin-top:16px"></div>
  </section>
  <section id="s-curves" hidden>
    <h2>탐색 효율</h2>
    <p class="lede">같은 평가 예산에서 탐색 방식별 best-so-far 보상.</p>
    <div class="card" id="p-curves"></div>
  </section>
  <section>
    <h2>군집 설명</h2>
    <p class="lede">눈에 보이는 군집이 어떤 변수 때문에 생겼는지, 그 위치를 믿어도 되는지.</p>
    <div class="card">
      <div class="controls" role="group" aria-label="색 기준">
        <span style="font-size:12.5px;color:var(--text-muted);margin-right:4px">색 기준</span>
        <span id="p-modes" style="display:contents"></span>
      </div>
      <div id="p-scatter"></div>
    </div>
    <div class="card" style="margin-top:16px">
      <p class="panel-title">핵심–주변 보기</p>
      <p class="panel-note">같은 임베딩에 원본 공간 기준 <b>군집 핵심도</b>로 크기·투명도를 준 그림.</p>
      <div id="p-core"></div>
    </div>
    <div class="grid g2" id="p-cards" style="margin-top:16px"></div>
    <div class="card" id="p-ctable" style="margin-top:16px"></div>
    <div id="p-warn"></div>
  </section>
  <section>
    <h2>데이터 분석</h2>
    <p class="lede">결과를 어디까지 믿을지 가늠하는 데이터 자체의 성질.</p>
    <div id="p-dataset"></div>
  </section>
`;

function render(root, D) {
  root.innerHTML = SKELETON;
  root.classList.toggle("viz-interactive", !!D.interactive);
  const q = (id) => root.querySelector("#" + id);

  P.hero(q("p-hero"), D);
  P.tiles(q("p-tiles"), D);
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
  /* tests/test_zoom_math.js용 — 페이지 API는 아니다 */
  _fitTransform: fitTransform, _zoomDomain: zoomDomain,
};
})();
