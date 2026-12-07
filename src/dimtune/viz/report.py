"""Self-contained HTML report: model comparison, data analysis, cluster explanation.

One file, no CDN, no build step. The panels are rendered by `assets/viz.js`
against `assets/viz.css`; both are inlined here so the output stays a single
file, and the studio page loads the same two assets over HTTP so the report and
the app cannot drift apart.

Chart conventions: dot plots rather than bars (the metrics sit in a narrow band
near 1.0, so a truncated axis is the honest choice and each panel prints its own
bounds), colour follows the entity, signed feature effects use the diverging
pair, and every chart has a table twin.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .palette import (
    CATEGORICAL,
    DIVERGING_HIGH,
    DIVERGING_LOW,
    METHOD_COLORS,
    OTHER,
    SEARCHER_COLORS,
    SEQUENTIAL,
    as_css_vars,
)

ASSETS = Path(__file__).parent / "assets"

METRIC_LABELS = {
    "trustworthiness": "Trustworthiness",
    "continuity": "Continuity",
    "knn_accuracy": "kNN accuracy",
    "distance_correlation": "Distance correlation",
}

METRIC_HELP = {
    "trustworthiness": "Are points that look close actually close in the original? "
                       "Low means clusters appeared that are not there.",
    "continuity": "Are points close in the original still close here? Low means a cluster was torn apart.",
    "knn_accuracy": "How well the labels can be guessed from the 2-D coordinates alone.",
    "distance_correlation": "Agreement of pairwise distance ranks. Global structure.",
}


def render_tokens() -> dict:
    """Labels + colour slots handed to the JS layer (report and studio alike)."""
    return {
        "metric_labels": METRIC_LABELS,
        "metric_help": METRIC_HELP,
        "categorical": CATEGORICAL,
        "sequential": SEQUENTIAL,
        "method_colors": METHOD_COLORS,
        "searcher_colors": SEARCHER_COLORS,
        "diverging": {"low": DIVERGING_LOW, "high": DIVERGING_HIGH},
        "other": OTHER,
    }


def asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def build_report(payload: dict) -> str:
    """Render the full HTML document for a prepared payload (see viz/pipeline.py)."""
    data = json.dumps({**payload, "_tokens": render_tokens()},
                      ensure_ascii=False, default=_json_default)
    data = data.replace("</", "<\\/")  # never let a value close the script tag

    return (
        _TEMPLATE
        .replace("__CSS_VARS__", as_css_vars())
        .replace("__VIZ_CSS__", asset("viz.css"))
        .replace("__TITLE__", _escape(payload.get("dataset", {}).get("name", "DimTune")))
        .replace("__PAYLOAD__", data)
        .replace("__VIZ_JS__", asset("viz.js"))
    )


def write_report(path: str | Path, payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(build_report(payload), encoding="utf-8")
    return path


def _json_default(o):
    import numpy as np

    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    raise TypeError(f"not JSON serializable: {type(o)}")


def _escape(s: str) -> str:
    return (
        str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        .replace('"', "&quot;")
    )


_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>DimTune report · __TITLE__</title>
<style>
:root, .viz-root {
  color-scheme: light;
__CSS_VARS__
}
__VIZ_CSS__
</style>
</head>
<body>
<div class="wrap">
  <header class="page">
    <h1>DimTune result report</h1>
    <div class="sub" id="pagesub"></div>
  </header>
  <div class="viz-root" id="panels"></div>
  <footer class="page">
    DimTune · Team DimforAll
  </footer>
</div>

<script id="dimtune-data" type="application/json">__PAYLOAD__</script>
<script>
__VIZ_JS__
</script>
<script>
(function () {
  const D = JSON.parse(document.getElementById("dimtune-data").textContent);
  document.getElementById("pagesub").innerHTML = DimTuneViz.summary(D);
  DimTuneViz.render(document.getElementById("panels"), D);
})();
</script>
</body>
</html>
"""
