"""Validated colour tokens for every DimTune visual (report HTML + figures).

Single source of truth: the HTML report and any matplotlib figure read the
same hexes, so a chart never drifts from the dashboard.

The palette is the light/white-surface instance. It was validated against the
report's actual surface (``#ffffff``) rather than a generic light grey:

    lightness band   PASS  (all 8 inside L 0.43-0.77)
    chroma floor     PASS  (all 8 >= 0.1)
    CVD separation   PASS  (worst adjacent yellow<->aqua dE 9.1, protan)
    normal-vision    PASS  (worst adjacent magenta<->yellow dE 19.6)
    contrast         WARN  (aqua/yellow/magenta below 3:1 on white)

The contrast WARN is answered by *relief*, not by re-stepping: every chart in
the report ships direct labels (cluster ids are drawn at the centroids, bar
values at the bar ends) plus a table view. Identity is therefore never carried
by hue alone.

Slot assignment is by **entity**, fixed for the whole report — `pca` is blue
everywhere, in the bars, the thumbnails and the table swatches. Filtering or
re-ranking never repaints a survivor.
"""
from __future__ import annotations

# ---------------------------------------------------------------------------
# Categorical - assign in this order, never cycle past slot 8
# ---------------------------------------------------------------------------
CATEGORICAL: list[str] = [
    "#2a78d6",  # 1 blue
    "#eb6834",  # 2 orange
    "#1baf7a",  # 3 aqua
    "#eda100",  # 4 yellow
    "#e87ba4",  # 5 magenta
    "#008300",  # 6 green
    "#4a3aa7",  # 7 violet
    "#e34948",  # 8 red
]
MAX_SERIES = len(CATEGORICAL)

#: DR methods keep a fixed slot across every panel of the report.
METHOD_COLORS: dict[str, str] = {
    "pca": CATEGORICAL[0],
    "umap": CATEGORICAL[1],
    "tsne": CATEGORICAL[2],
    "pacmap": CATEGORICAL[6],
}

#: Searchers in the transfer panel (own entity domain, own fixed slots).
SEARCHER_COLORS: dict[str, str] = {
    "rl": CATEGORICAL[0],
    "bo": CATEGORICAL[1],
    "random": CATEGORICAL[2],
}

# ---------------------------------------------------------------------------
# Sequential (magnitude: per-point neighbourhood reliability) - one hue, light->dark
# ---------------------------------------------------------------------------
SEQUENTIAL: list[str] = [
    "#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec",
    "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab",
]

# ---------------------------------------------------------------------------
# Diverging (polarity: signed feature effect vs the global mean)
# blue <-> red, neutral grey midpoint. Never a hue at the middle.
# ---------------------------------------------------------------------------
DIVERGING_LOW = "#2a78d6"    # feature is *below* the global mean in this cluster
DIVERGING_HIGH = "#e34948"   # feature is *above* the global mean
DIVERGING_MID = "#f0efec"

# ---------------------------------------------------------------------------
# Chrome & ink (white surface)
# ---------------------------------------------------------------------------
SURFACE = "#ffffff"
PAGE = "#ffffff"
INK_PRIMARY = "#0b0b0b"
INK_SECONDARY = "#52514e"
INK_MUTED = "#898781"
GRIDLINE = "#e1e0d9"
AXIS = "#c3c2b7"
BORDER = "rgba(11,11,11,0.10)"
OTHER = "#898781"  # the "fold the tail into Other" slot - deliberately neutral

FONT_STACK = 'system-ui, -apple-system, "Segoe UI", "Malgun Gothic", sans-serif'


def series_color(i: int) -> str:
    """Categorical slot `i`, folding everything past slot 8 into the Other grey."""
    return CATEGORICAL[i] if 0 <= i < MAX_SERIES else OTHER


def as_css_vars() -> str:
    """The palette as a CSS custom-property block for the report's `.viz-root`."""
    lines = [
        f"  --font: {FONT_STACK};",
        f"  --surface-1: {SURFACE};",
        f"  --page: {PAGE};",
        f"  --text-primary: {INK_PRIMARY};",
        f"  --text-secondary: {INK_SECONDARY};",
        f"  --text-muted: {INK_MUTED};",
        f"  --gridline: {GRIDLINE};",
        f"  --axis: {AXIS};",
        f"  --border: {BORDER};",
        f"  --other: {OTHER};",
        f"  --diverging-low: {DIVERGING_LOW};",
        f"  --diverging-high: {DIVERGING_HIGH};",
        f"  --diverging-mid: {DIVERGING_MID};",
    ]
    lines += [f"  --series-{i + 1}: {c};" for i, c in enumerate(CATEGORICAL)]
    return "\n".join(lines)
