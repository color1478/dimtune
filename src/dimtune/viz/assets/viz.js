/* DimTune result panels - the rendering layer, shared by the static report
 * (render) and the studio (panels.*).
 *
 *   render(rootEl, data)      the whole stack in one column
 *   panels.<name>(el, data)   one panel into one element
 *   setMode(m) / setCoreCut(v)  colour mode / core cutoff, redrawn in place
 *   reward(metrics, w)        the JS twin of metrics.weighted_reward
 *
 * When data.interactive is true the candidate thumbnails become buttons and a
 * click fires a `dimtune:select` CustomEvent carrying the candidate.
 */
window.DimTuneViz = (function () {
"use strict";

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const f2 = (v) => (v == null ? "—" : (+v).toFixed(2));
const f3 = (v) => (v == null ? "—" : (+v).toFixed(3));
const pct = (v) => (v == null ? "—" : (100 * v).toFixed(1) + "%");

function paramText(p) {
  const keys = Object.keys(p || {});
  if (!keys.length) return "no parameters";
  return keys.map((k) => k + "=" + p[k]).join(" · ");
}

/* The JS twin of dimtune.metrics.weighted_reward. Weights of unavailable
   metrics (knn_accuracy without labels) are redistributed, not dropped. The
   studio rescores without a round trip, so the two must agree exactly. */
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
                ds.n.toLocaleString() + " samples × " + ds.d.toLocaleString() + " variables"];
  if (ds.n_classes) bits.push(ds.n_classes + " classes");
  if (it.text) bits.push("intent: &ldquo;" + esc(it.text) + "&rdquo;");
  return bits.join(" &nbsp;·&nbsp; ");
}

/* ---- in-cell bars ------------------------------------------------------
   The metrics sit near 1.0, so drawing from zero makes every cell a full
   block. Scale to the column's observed range (the minimum still keeps 10%)
   and print that range in the header. */
function colScale(values) {
  const vs = values.filter((v) => v != null && isFinite(v));
  if (!vs.length) return null;
  let lo = Math.min(...vs), hi = Math.max(...vs);
  if (hi - lo < 1e-9) { lo -= 0.005; hi += 0.005; }
  return { lo: lo, hi: hi, at: (v) => 0.1 + 0.9 * (v - lo) / (hi - lo) };
}

/** A <td> holding the number with a bar under it. */
function barTd(v, sc, color, fmt) {
  if (v == null) return '<td class="numcell"><span class="nv">—</span></td>';
  const w = sc ? Math.max(0, Math.min(1, sc.at(v))) : 0;
  return '<td class="numcell"><span class="nv">' + (fmt || f3)(v) + "</span>" +
    '<span class="nb"><i style="width:' + (100 * w).toFixed(1) + "%;background:" +
    (color || "var(--series-1)") + '"></i></span></td>';
}

/** Append the column's bar scale to its header, in the cell's own format. */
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
    /* -1 is the Other slot - guard both ends, never wrap. */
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

/* ---- zoom --------------------------------------------------------------
   The domain is module state, not per plot, so switching standard <-> core
   keeps you on the same patch. It resets when the shown config changes (a
   rectangle picked on t-SNE means nothing on PCA). */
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

const ZOOM_HINT = " · drag to zoom / double-click to reset";

function resetZoom() {
  if (!zoom) return;
  zoom = null;
  repaintPlots();
}

/** Drop the zoom when the shown config changes. */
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

/** Wire box-select zoom and double-click reset onto a scatter canvas. */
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
    tip.innerHTML = '<div class="t-h">point #' + (S.index ? S.index[bi] : bi) + "</div>" +
      rowsFor(bi).map((r) => '<div class="t-r"><span>' + esc(r[0]) + "</span><b>" + esc(r[1]) + "</b></div>").join("");
    tip.style.opacity = 1;
    /* Anchor to the picked point, not the cursor: the hit radius is 24px, so
       following the cursor detaches the tooltip from what it describes. Flip
       to the left of the point when there is no room on the right. */
    const px = geom.px(bi), py = geom.py(bi), gap = 12;
    const tw = tip.offsetWidth;
    const left = (px + gap + tw > rect.width) ? px - gap - tw : px + gap;
    tip.style.left = Math.max(0, Math.min(left, rect.width - tw)) + "px";
    const th = tip.offsetHeight;
    tip.style.top = Math.max(0, Math.min(py - th / 2, rect.height - th)) + "px";
  });
  canvas.addEventListener("mouseleave", () => { tip.style.opacity = 0; });
}

/* State that survives a re-render - switching candidate keeps the colour mode. */
let mode = "cluster";
let coreCut = 0.5;
const mounted = { scatter: null, core: null };   /* {el, D} of the live plots */

/* ==========================================================================
   Panels
   ========================================================================== */
const P = {};

/* ---- recommendation ---------------------------------------------------- */
P.hero = function (el, D) {
  const C = colorsOf(D), b = D.best;
  const why = D.clusters_quality && D.clusters_quality.ari != null
    ? "cluster-class agreement (ARI) " + f2(D.clusters_quality.ari)
    : "no labels";
  const how = b.selected_by === "cql_policy" ? "picked by the CQL policy"
                                             : "best reward of " + D.candidates.length + " candidates";
  el.innerHTML =
    '<div class="hero">' +
      '<div><div style="font-size:12px;color:var(--text-muted)">intent-weighted reward R</div>' +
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
      ? '<div class="v na">needs labels</div>'
      : '<div class="v">' + f3(v) + '</div><div class="meter"><i style="width:' +
        (100 * v).toFixed(1) + '%"></i></div>';
    return '<div class="card tile"><div class="k">' + esc(T.metric_labels[k]) +
      ' · w ' + pct(w[k]) + '</div>' + val +
      '<div class="help">' + esc(T.metric_help[k]) + '</div></div>';
  }).join("");
};

/* ---- model comparison -------------------------------------------------- */
function dotPanel(title, note, rows) {
  const live = rows.filter((r) => r.value != null);
  if (!live.length) {
    return '<div><p class="panel-title">' + esc(title) + '</p><p class="panel-note">' + esc(note) +
      '</p><p style="font-size:12.5px;color:var(--text-muted)">no labels</p></div>';
  }
  const vals = live.map((r) => r.value);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  const pad = Math.max((hi - lo) * 0.35, 0.01);
  lo = Math.max(0, lo - pad); hi = Math.min(1, hi + pad);
  const W = 300, L = 74, R = 44, rowH = 26, H = rows.length * rowH + 22;
  const x = (v) => L + (W - L - R) * (v - lo) / (hi - lo || 1);

  let s = '<svg viewBox="0 0 ' + W + ' ' + H + '" width="100%" height="' + H +
          '" role="img" aria-label="' + esc(title) + '">';
  [lo, hi].forEach((g) => {   /* just the two bounds */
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

  const panels = [dotPanel("Intent-weighted reward R", "selection criterion · axis is the observed range",
    best.map((c) => ({ name: c.method.toUpperCase(), value: c.reward, color: C.method(c.method) })))];
  Object.keys(T.metric_labels).forEach((k) => {
    panels.push(dotPanel(T.metric_labels[k], "best config per method",
      best.map((c) => ({ name: c.method.toUpperCase(), value: c.metrics[k], color: C.method(c.method) }))));
  });

  const mk = Object.keys(T.metric_labels);
  const scales = {
    reward: colScale(D.candidates.map((c) => c.reward)),
    elapsed_sec: colScale(D.candidates.map((c) => c.elapsed_sec)),
  };
  mk.forEach((k) => { scales[k] = colScale(D.candidates.map((c) => c.metrics[k])); });

  const head = "<tr><th>Method</th><th>Parameters</th>" +
    mk.map((k) => scaleHead(T.metric_labels[k], scales[k])).join("") +
    scaleHead("Reward R", scales.reward) + scaleHead("Time (s)", scales.elapsed_sec) + "</tr>";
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
    '<div class="controls" style="margin:16px 0 0"><button class="link" data-toggle="cmp-table">show table</button></div>' +
    '<div class="tablewrap" id="cmp-table" hidden><table><thead>' + head + "</thead><tbody>" + rows + "</tbody></table></div>";
  wireToggles(el);
};

/* ---- candidate thumbnails ---------------------------------------------- */
P.thumbs = function (el, D, opts) {
  opts = opts || {};
  const C = colorsOf(D);
  const cur = D.showing || D.best;
  const same = (c) => c.method === cur.method && paramText(c.params) === paramText(cur.params);
  /* The colour key is fixed for the session - same points, same colours, only
     the layout differs. */
  const key = (D.candidates[0] && D.candidates[0].thumb && D.candidates[0].thumb.color_by) === "label"
    ? "true label" : "cluster";
  const note = "colour = " + key + " (fixed) · border = method" +
    (D.interactive ? " · click to swap the big picture" : "");

  const LAYOUT = { list: "thumblist", strip: "thumbstrip" };
  el.innerHTML =
    (opts.bare ? "" : '<p class="panel-title">Candidate embeddings</p><p class="panel-note">' + note + "</p>") +
    '<div class="' + (LAYOUT[opts.layout] || "grid g4") + '">' +
    D.candidates.map((c, i) =>
      '<div class="thumbcell" data-idx="' + i + '"' + (same(c) ? ' aria-current="true"' : "") +
      (D.interactive ? ' role="button" tabindex="0"' : "") + '>' +
      '<canvas class="thumb" data-c="' + i + '" style="border:2px solid ' + C.method(c.method) + '"></canvas>' +
      '<div style="font-size:12px;margin-top:6px"><b>' + esc(c.method.toUpperCase()) + "</b> " +
      '<span style="color:var(--text-muted)">R=' + f3(c.reward) + "</span>" +
      (same(c) ? ' <span class="cur">· showing</span>' : "") + "</div>" +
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

/* ---- search efficiency -------------------------------------------------- */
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

  let s = '<svg viewBox="0 0 ' + W + " " + H + '" width="100%" height="' + H + '" role="img" aria-label="search curves">';
  for (let t = 0; t <= 4; t++) {
    const v = lo + (hi - lo) * t / 4, y = Yc(v);
    s += '<line x1="' + L + '" y1="' + y + '" x2="' + (W - R) + '" y2="' + y + '" stroke="var(--gridline)" stroke-width="1"/>';
    s += '<text x="' + (L - 8) + '" y="' + (y + 4) + '" font-size="11" text-anchor="end" fill="var(--text-muted)" style="font-variant-numeric:tabular-nums">' + f2(v) + "</text>";
  }
  s += '<line x1="' + L + '" y1="' + (H - B) + '" x2="' + (W - R) + '" y2="' + (H - B) + '" stroke="var(--axis)" stroke-width="1"/>';
  for (let i = 0; i < nmax; i += Math.max(1, Math.ceil(nmax / 10))) {
    s += '<text x="' + X(i) + '" y="' + (H - B + 18) + '" font-size="11" text-anchor="middle" fill="var(--text-muted)">' + (i + 1) + "</text>";
  }
  s += '<text x="' + ((L + W - R) / 2) + '" y="' + (H - 6) + '" font-size="11.5" text-anchor="middle" fill="var(--text-muted)">evaluations (cumulative)</text>';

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

  const head = "<tr><th>Evaluations</th>" + series.map((x) => "<th>" + esc(x.label || x.name) + "</th>").join("") + "</tr>";
  let body = "";
  for (let i = 0; i < nmax; i++) {
    body += "<tr><td>" + (i + 1) + "</td>" +
      series.map((x) => "<td>" + f3(x.values[Math.min(i, x.values.length - 1)]) + "</td>").join("") + "</tr>";
  }
  el.innerHTML =
    '<div class="legend">' + series.map((x) =>
      '<span><i class="dot" style="background:' + color(x.name) + '"></i>' + esc(x.label || x.name) + "</span>").join("") + "</div>" +
    s +
    '<div class="controls" style="margin:16px 0 0"><button class="link" data-toggle="curve-table">show table</button></div>' +
    '<div class="tablewrap" id="curve-table" hidden><table><thead>' + head + "</thead><tbody>" + body + "</tbody></table></div>";
  wireToggles(el);
  return true;
};

/* ---- standard scatter ---------------------------------------------------- */
P.scatter = function (el, D) {
  mounted.scatter = { el: el, D: D };
  const C = colorsOf(D), S = D.scatter;
  if (mode === "label" && !S.label) mode = "cluster";
  syncZoomKey(D);

  el.innerHTML =
    '<div class="legend" data-slot="legend"></div>' +
    '<div class="scatter-shell"><canvas class="scatter" data-slot="canvas"></canvas>' +
    '<button class="zoomreset" data-slot="zr" type="button" hidden>reset zoom</button>' +
    '<div class="tooltip" data-slot="tip"></div></div>' +
    '<p class="axis-note" data-slot="note"></p>';

  const cv = el.querySelector("[data-slot=canvas]");
  const shell = el.querySelector(".scatter-shell");
  cv._S = S;
  cv._clickable = !!D.interactive;
  el.querySelector("[data-slot=zr]").addEventListener("click", resetZoom);
  attachZoom(shell, cv, el.querySelector("[data-slot=tip]"));
  attachHover(cv, el.querySelector("[data-slot=tip]"), S, (i) => {
    const rows = [["cluster", "C" + S.cluster[i]]];
    if (S.label) rows.push(["true label", S.label[i]]);
    rows.push(["neighbours kept", pct(S.reliability[i])]);
    if (S.core) rows.push(["cluster coreness", f2(S.core[i])]);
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
        ' <span style="color:var(--text-muted)">' + c.size.toLocaleString() + "</span></span>").join("");
      note.textContent = "numbered by size from C0, drawn on the plot";
    } else if (mode === "label") {
      legend.innerHTML = (D.label_slots || []).map((l, i) =>
        '<span><i class="dot" style="background:' + C.T.categorical[i] + '"></i>' + esc(l) + "</span>").join("") +
        (D.label_other ? '<span><i class="dot" style="background:' + C.T.other + '"></i>other ' + D.label_other + " classes</span>" : "");
      note.textContent = "top 8 classes get a colour, the rest fold into grey";
    } else {
      legend.innerHTML = '<span style="color:var(--text-secondary)">neighbours kept 0</span>' +
        '<span class="ramp">' + C.T.sequential.map((c) => '<i style="background:' + c + '"></i>').join("") +
        '</span><span style="color:var(--text-secondary)">1</span>';
      note.textContent = "distances around pale points are not reliable";
    }
    note.textContent += ZOOM_HINT;
  }
  cv._paint = paint;
  paint();
  observeResize(el, cv);
};

/* ---- core / edge scatter ------------------------------------------------ */
P.corePlot = function (el, D) {
  mounted.core = { el: el, D: D };
  const C = colorsOf(D), S = D.scatter;
  if (!S.core) { el.innerHTML = '<p class="panel-note">no coreness data</p>'; return; }
  syncZoomKey(D);

  el.innerHTML =
    '<div class="legend" data-slot="legend"></div>' +
    '<div class="scatter-shell"><canvas class="scatter" data-slot="canvas"></canvas>' +
    '<button class="zoomreset" data-slot="zr" type="button" hidden>reset zoom</button>' +
    '<div class="tooltip" data-slot="tip"></div></div>' +
    '<p class="axis-note" data-slot="note"></p>';

  const cv = el.querySelector("[data-slot=canvas]");
  el.querySelector("[data-slot=zr]").addEventListener("click", resetZoom);
  attachZoom(el.querySelector(".scatter-shell"), cv, el.querySelector("[data-slot=tip]"));
  attachHover(cv, el.querySelector("[data-slot=tip]"), S, (i) => {
    const rows = [["cluster", "C" + S.cluster[i]], ["cluster coreness", f3(S.core[i])]];
    if (S.label) rows.push(["true label", S.label[i]]);
    rows.push(["verdict", S.core[i] < coreCut ? "edge" : "core"]);
    return rows;
  });

  function paint() {
    /* High-dimensional distances concentrate: stretch to the observed range and
       print the real bounds in the caption. */
    let lo = Infinity, hi = -Infinity;
    for (let i = 0; i < S.core.length; i++) {
      if (S.core[i] < lo) lo = S.core[i];
      if (S.core[i] > hi) hi = S.core[i];
    }
    const span = hi - lo || 1;
    const t = (i) => (S.core[i] - lo) / span;

    const colors = S.cluster.map(C.cluster);
    /* Faint marks first so the cores end up on top. */
    const order = S.core.map((_, i) => i).sort((a, b) => S.core[a] - S.core[b]);
    cv._geom = drawPoints(cv, S, colors, {
      pad: 22, order: order, domain: zoom,
      styleFor: (i) => {
        const u = t(i);
        return S.core[i] < coreCut
          ? { r: 1.2 + 0.8 * u, alpha: 0.12 + 0.18 * u }    /* edge */
          : { r: 2.6 + 3.4 * u, alpha: 0.55 + 0.42 * u };   /* core */
      },
    });
    centroidLabels(cv, cv._geom, D, C);
    el.querySelector("[data-slot=zr]").hidden = !zoom;

    let below = 0;
    for (let i = 0; i < S.core.length; i++) if (S.core[i] < coreCut) below++;
    el.querySelector("[data-slot=legend]").innerHTML =
      '<span><i class="dot" style="width:14px;height:14px;background:var(--text-muted)"></i>' +
      'core (large, solid)</span>' +
      '<span><i class="dot" style="width:5px;height:5px;background:var(--text-muted);opacity:.3"></i>' +
      'edge (small, faint) · ' + below.toLocaleString() + " " +
      '<span style="color:var(--text-muted)">(' + pct(below / S.core.length) + ")</span></span>" +
      '<span style="color:var(--text-muted)">cutoff ' + f2(coreCut) + " · observed " +
      f2(lo) + "–" + f2(hi) + "</span>";
    el.querySelector("[data-slot=note]").textContent =
      "coreness = distance to its own cluster centre vs the nearest other centre, in the original " +
      D.dataset.d + " dimensions" + ZOOM_HINT;
  }
  cv._paint = paint;
  paint();
  observeResize(el, cv);
};

/* ---- cluster cards / table ---------------------------------------------- */
P.clusterCards = function (el, D) {
  const C = colorsOf(D);
  const maxEff = Math.max(0.5, ...D.clusters.flatMap((c) => c.top_features.map((f) => Math.abs(f.effect))));
  el.innerHTML = D.clusters.map((c) => {
    const meta = [
      c.size.toLocaleString() + " (" + pct(c.share) + ")",
      c.purity != null ? "mostly " + esc(c.dominant_label) + " · purity " + pct(c.purity) : null,
      "neighbours kept " + pct(c.reliability),
      c.core != null ? "mean coreness " + f2(c.core) : null,
    ].filter(Boolean).join(" · ");
    const feats = c.top_features.map((f) => {
      const w = Math.min(50, 50 * Math.abs(f.effect) / maxEff), up = f.effect >= 0;
      return '<div class="frow"><span class="fname" title="' + esc(f.name) + '">' + esc(f.name) + "</span>" +
        '<span class="divbar"><u></u><i style="' + (up ? "left:50%;" : "right:50%;") + "width:" +
        w.toFixed(1) + "%;background:" + (up ? C.T.diverging.high : C.T.diverging.low) + '"></i></span>' +
        '<span class="fval">' + (up ? "+" : "") + f2(f.effect) + "</span></div>";
    }).join("");
    return '<div class="ccard"><h3><span class="dot" style="background:' + C.cluster(c.id) + '"></span>Cluster C' + c.id +
      '<span class="chip">silhouette ' + f2(c.silhouette) + "</span></h3>" +
      '<div class="meta">' + meta + "</div>" +
      '<div style="font-size:12px;color:var(--text-muted);margin-bottom:4px">top variables (σ from the overall mean)</div>' +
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
  const head = "<tr><th>Cluster</th>" + scaleHead("Size", sc.size, N0) + "<th>Share</th>" +
    (hasLab ? "<th>Main class</th>" + scaleHead("Purity", sc.purity, P1) : "") +
    scaleHead("Silhouette", sc.silhouette) + scaleHead("Neighbours kept", sc.reliability, P1) +
    scaleHead("Mean coreness", sc.core) + scaleHead("Edge share", sc.periphery, P1) +
    '<th style="text-align:left">Top variables</th></tr>';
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
  el.innerHTML = '<p class="panel-title">Cluster summary</p>' +
    '<div class="tablewrap"><table><thead>' + head + "</thead><tbody>" + body + "</tbody></table></div>";
};

/* ---- data profile -------------------------------------------------------- */
P.dataset = function (el, D) {
  const ds = D.dataset, q = D.clusters_quality || {};
  const tiles = [
    ["Samples", ds.n.toLocaleString(), "after preprocessing · max 5,000 stratified"],
    ["Original dimensions", ds.d.toLocaleString(), ds.d + "-D → 2-D"],
    ["Dims for 95% variance", ds.intrinsic_dim_95, "near 2 means PCA is enough"],
    ["Cluster-class agreement", q.ari != null ? f2(q.ari) : "—", "ARI · 1 means cluster = class"],
  ];
  const cc = ds.class_counts;
  const dist = cc && cc.length
    ? '<p class="panel-title">Class balance</p><p class="panel-note">imbalance ' +
      f2(ds.imbalance) + "× — the larger it is, the more kNN accuracy is flattered.</p>" +
      (function () {
        const max = Math.max(...cc.map((r) => r[1]));
        return cc.map((r) =>
          '<div class="frow" style="grid-template-columns:minmax(0,1fr) 220px 64px">' +
          '<span class="fname">class ' + esc(r[0]) + "</span>" +
          '<span class="meter" style="margin:0"><i style="width:' + (100 * r[1] / max).toFixed(1) + '%"></i></span>' +
          '<span class="fval">' + r[1].toLocaleString() + "</span></div>").join("");
      })()
    : '<p class="panel-title">Class balance</p><p class="panel-note">no labels — the kNN weight is redistributed over the other metrics.</p>';

  el.innerHTML =
    '<div class="grid g4">' + tiles.map((t) =>
      '<div class="card tile"><div class="k">' + esc(t[0]) + '</div><div class="v">' + esc(t[1]) +
      '</div><div class="help">' + esc(t[2]) + "</div></div>").join("") + "</div>" +
    '<div class="card" style="margin-top:16px">' + dist + "</div>";
};

/** Warnings, only when the numbers earn them. */
P.warnings = function (el, D) {
  const q = D.clusters_quality || {};
  let html = "";
  if (q.low_reliability_share > 0.25) {
    html += '<div class="warnbox"><b>Caution</b> ' + pct(q.low_reliability_share) +
      ' of points lost more than half their original neighbours. Do not read distances between clusters.</div>';
  }
  if (q.periphery_share > 0.3) {
    html += '<div class="warnbox"><b>Caution</b> ' + pct(q.periphery_share) +
      ' of points sit closer to another cluster centre in the original. Check the core / edge view.</div>';
  }
  el.innerHTML = html;
  return !!html;
};

/* ---- controls the studio places itself ---------------------------------- */
P.colorModes = function (el, D) {
  const opts = [["cluster", "Cluster"], ["label", "True label"], ["reliability", "Neighbours kept"]];
  el.innerHTML = opts.map(([m, label]) =>
    '<button class="seg" data-mode="' + m + '" aria-pressed="' + (m === mode) + '"' +
    (m === "label" && !D.scatter.label ? " disabled title=\"no labels\"" : "") +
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
      b.textContent = t.hidden ? "show table" : "hide table";
    });
  });
}

/** Repaint when the box changes size. */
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
    <h2>Recommendation</h2>
    <p class="lede">The combination with the highest weighted reward R, after turning the intent into metric weights.</p>
    <div class="card" id="p-hero"></div>
    <div class="grid g4" id="p-tiles" style="margin-top:16px"></div>
  </section>
  <section>
    <h2>Model comparison</h2>
    <p class="lede">Metrics per candidate. The same colour is always the same method.</p>
    <div class="card" id="p-compare"></div>
    <div class="card" id="p-thumbs" style="margin-top:16px"></div>
  </section>
  <section id="s-curves" hidden>
    <h2>Search efficiency</h2>
    <p class="lede">Best-so-far reward per search method, on the same evaluation budget.</p>
    <div class="card" id="p-curves"></div>
  </section>
  <section>
    <h2>Cluster explanation</h2>
    <p class="lede">Which variables make the visible clusters, and whether their positions can be trusted.</p>
    <div class="card">
      <div class="controls" role="group" aria-label="colour by">
        <span style="font-size:12.5px;color:var(--text-muted);margin-right:4px">colour by</span>
        <span id="p-modes" style="display:contents"></span>
      </div>
      <div id="p-scatter"></div>
    </div>
    <div class="card" style="margin-top:16px">
      <p class="panel-title">Core / edge view</p>
      <p class="panel-note">The same embedding, with size and opacity set by <b>cluster coreness</b> measured in the original space.</p>
      <div id="p-core"></div>
    </div>
    <div class="grid g2" id="p-cards" style="margin-top:16px"></div>
    <div class="card" id="p-ctable" style="margin-top:16px"></div>
    <div id="p-warn"></div>
  </section>
  <section>
    <h2>Data profile</h2>
    <p class="lede">Properties of the data itself, for judging how far to trust the result.</p>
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
  /* exported for tests/test_zoom_math.js - not part of the page API */
  _fitTransform: fitTransform, _zoomDomain: zoomDomain,
};
})();
