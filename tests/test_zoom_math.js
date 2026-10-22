/* Box-select zoom geometry, checked without a browser.
 *
 * The canvas parts of the scatter can't run headless, but the maths that
 * decides *what you end up looking at* after dragging a box can — and that is
 * where an off-by-one or a flipped axis would silently show the wrong region.
 *
 * Driven by tests/test_viz.py::test_zoom_math — prints JSON {ok, failures}.
 */
const fs = require("fs");
const path = require("path");

global.window = {};
new Function(fs.readFileSync(
  path.join(__dirname, "..", "src", "dimtune", "viz", "assets", "viz.js"), "utf8")).call(global);
const V = global.window.DimTuneViz;

const failures = [];
const check = (name, cond, got) => { if (!cond) failures.push(name + " (got " + JSON.stringify(got) + ")"); };
const near = (a, b, eps) => Math.abs(a - b) < (eps == null ? 1e-9 : eps);

/* A 200x100 spread drawn into a 400x300 box with 20px padding. */
const xs = [0, 100, 200], ys = [0, 50, 100];
const W = 400, H = 300, PAD = 20;
const t = V._fitTransform(xs, ys, W, H, PAD, null);

// --- the fit itself -------------------------------------------------------
// Equal aspect means only the *binding* axis reaches the padding; here the
// data is 200 wide and 100 tall in a 360x260 usable box, so x binds and the
// vertical extent is centred with slack above and below.
check("binding axis (x) reaches the padding", near(t.px_at(0), PAD), t.px_at(0));
check("binding axis (x) reaches the far padding", near(t.px_at(200), W - PAD), t.px_at(200));
check("free axis (y) is centred", near(t.py_at(0) + t.py_at(100), H, 1e-6), t.py_at(0) + t.py_at(100));
check("free axis (y) has slack, not padding", t.py_at(0) < H - PAD, t.py_at(0));
check("y axis points up", t.py_at(100) < t.py_at(0), [t.py_at(100), t.py_at(0)]);
const spanY = t.py_at(0) - t.py_at(100);
check("equal aspect keeps y half of x", near(spanY, (t.px_at(200) - t.px_at(0)) / 2, 1e-6), spanY);

// --- pixel <-> data round trip -------------------------------------------
[0, 37, 100, 163, 200].forEach((v) => {
  check("x round trip at " + v, near(t.x_of(t.px_at(v)), v, 1e-9), t.x_of(t.px_at(v)));
});
[0, 25, 50, 100].forEach((v) => {
  check("y round trip at " + v, near(t.y_of(t.py_at(v)), v, 1e-9), t.y_of(t.py_at(v)));
});

// --- zoom domain from a dragged box --------------------------------------
// drag a box around the data rectangle [50,150] x [20,80]
const ax = t.px_at(50), ay = t.py_at(80), bx = t.px_at(150), by = t.py_at(20);
const d0 = V._zoomDomain(t, ax, ay, bx, by, 0);
check("no padding -> exactly the selection",
  near(d0[0], 50, 1e-6) && near(d0[1], 150, 1e-6) && near(d0[2], 20, 1e-6) && near(d0[3], 80, 1e-6), d0);

const d1 = V._zoomDomain(t, ax, ay, bx, by, 0.10);
check("10% padding widens x by 10 each side", near(d1[0], 40, 1e-6) && near(d1[1], 160, 1e-6), [d1[0], d1[1]]);
check("10% padding widens y by 6 each side", near(d1[2], 14, 1e-6) && near(d1[3], 86, 1e-6), [d1[2], d1[3]]);
check("padded domain contains the unpadded one",
  d1[0] < d0[0] && d1[1] > d0[1] && d1[2] < d0[2] && d1[3] > d0[3], [d0, d1]);

// dragging the other way round must give the same box
const d2 = V._zoomDomain(t, bx, by, ax, ay, 0.10);
check("drag direction does not matter", JSON.stringify(d1) === JSON.stringify(d2), [d1, d2]);

// a click (zero-area box) must not zoom
check("degenerate box is rejected", V._zoomDomain(t, 100, 100, 100, 100, 0.1) === null, "not null");
check("zero-height box is rejected", V._zoomDomain(t, 100, 100, 200, 100, 0.1) === null, "not null");

// --- zooming actually magnifies ------------------------------------------
const tz = V._fitTransform(xs, ys, W, H, PAD, d1);
check("zoomed scale is larger", tz.scale > t.scale, [t.scale, tz.scale]);
// the selection must be fully on screen after zooming (that is what padding buys)
[[50, 20], [150, 80], [50, 80], [150, 20]].forEach(([x, y]) => {
  const p = tz.px_at(x), q = tz.py_at(y);
  check("corner (" + x + "," + y + ") stays inside the canvas",
    p >= 0 && p <= W && q >= 0 && q <= H, [p, q]);
});

process.stdout.write(JSON.stringify({ ok: failures.length === 0, failures: failures }));
