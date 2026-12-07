"""Assemble visualization payloads: evaluate candidates -> explain -> serialize.

Three entry points, layered so the studio can do incrementally what the static
report does in one shot:

    evaluate_config   one (method, params) -> metrics, reward, thumbnail
    explain_config    one (method, params) -> scatter + cluster explanations
    build_payload     a whole candidate set -> the full report payload

`scripts/visualize.py` calls `build_payload`; the studio page calls the first
two per config so it can show progress and let the user pivot between configs
without recomputing everything.
"""
from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np

from ..cache import EmbeddingCache
from ..data import Dataset
from ..dr.methods import DR_METHODS, neighbor_configs
from ..metrics import weighted_reward
from ..metrics.quality import METRIC_NAMES
from ..rl.env import default_params
from .explain import (MAX_CLUSTERS, describe_dataset, explain_clusters,
                      feature_profile, feature_relations)

Config = tuple[str, dict[str, Any]]

DEFAULT_MAX_POINTS = 4000
DEFAULT_THUMB_POINTS = 900


def select_candidates(
    methods: Optional[Sequence[str]] = None, per_method: int = 4
) -> list[Config]:
    """A small, deterministic spread of grid configs per method.

    The default config comes first (it is what the RL episode starts from),
    then evenly spaced points along the enumeration so the comparison covers
    the ends of each axis rather than clustering in one corner.
    """
    out: list[Config] = []
    for m in methods or DR_METHODS:
        configs = list(neighbor_configs(m))
        if len(configs) <= per_method:
            picked = configs
        else:
            dflt = default_params(m)
            rest = [c for c in configs if c != dflt]
            idx = np.linspace(0, len(rest) - 1, per_method - 1).round().astype(int)
            picked = [dflt] + [rest[i] for i in dict.fromkeys(idx.tolist())]
        out.extend((m, c) for c in picked)
    return out


def subsample(n: int, cap: int, random_state: int = 42) -> np.ndarray:
    """Stable index subset — the same points across every config, so thumbnails
    of different methods are genuinely comparable."""
    if n <= cap:
        return np.arange(n)
    rng = np.random.default_rng(random_state)
    return np.sort(rng.choice(n, size=cap, replace=False))


def label_palette(y: Optional[np.ndarray]) -> tuple[list, int]:
    """Top classes that get a categorical slot, plus how many fold into "other".

    Past the palette's 8 slots a 9th hue would have to be generated or cycled,
    which is exactly what the colour rules forbid — so the tail folds to grey
    and the per-point label stays reachable through the tooltip and the tables.
    """
    if y is None:
        return [], 0
    vals, counts = np.unique(y, return_counts=True)
    ranked = [_plain(vals[i]) for i in np.argsort(-counts)]
    if len(ranked) > MAX_CLUSTERS:
        return ranked[: MAX_CLUSTERS - 1], len(ranked) - (MAX_CLUSTERS - 1)
    return ranked, 0


def _round(a: np.ndarray, nd: int = 2) -> list[float]:
    return [round(float(v), nd) for v in a]


def thumb_colors(dataset: Dataset, idx: np.ndarray, fallback: np.ndarray) -> dict:
    """Colour key for the thumbnails, held FIXED for a whole session.

    True labels when they exist (stable, and the same mapping the scatter's
    the true-label mode uses), otherwise the reference clustering. Never the
    per-config clustering — that would repaint every thumbnail each time the
    user pivots to another candidate.
    """
    if dataset.y is not None:
        slots, _ = label_palette(dataset.y)
        pos = {str(v): i for i, v in enumerate(slots)}
        return {"by": "label", "c": [pos.get(str(_plain(v)), -1) for v in dataset.y[idx]]}
    return {"by": "cluster", "c": [int(v) for v in fallback[idx]]}


# ---------------------------------------------------------------------------
# One config at a time
# ---------------------------------------------------------------------------
def evaluate_config(
    dataset: Dataset,
    method: str,
    params: dict,
    weights: dict[str, float],
    cache: EmbeddingCache,
    *,
    thumb_idx: Optional[np.ndarray] = None,
    thumb_colors: Optional[dict] = None,
    random_state: int = 42,
) -> dict:
    """Metrics + intent-weighted reward + a thumbnail for one (method, params)."""
    rec = cache.get_or_compute(dataset, method, params, random_state=random_state)
    Y = np.asarray(rec["embedding"])
    out = {
        "method": method,
        "params": params,
        "metrics": {k: rec["metrics"].get(k) for k in METRIC_NAMES},
        "reward": weighted_reward(rec["metrics"], weights),
        "elapsed_sec": rec.get("elapsed_sec", 0.0),
    }
    if thumb_idx is not None:
        out["thumb"] = {
            "x": _round(Y[thumb_idx, 0]),
            "y": _round(Y[thumb_idx, 1]),
            "cluster": (thumb_colors or {}).get("c", [0] * len(thumb_idx)),
            "color_by": (thumb_colors or {}).get("by", "cluster"),
        }
    return out


def explain_config(
    dataset: Dataset,
    method: str,
    params: dict,
    cache: EmbeddingCache,
    *,
    max_points: int = DEFAULT_MAX_POINTS,
    top_features: int = 6,
    random_state: int = 42,
) -> dict:
    """Scatter + per-cluster explanations for one config.

    The clustering is run on *this* embedding: the cards must describe the
    blobs the user is actually looking at, not blobs from another projection.
    """
    rec = cache.get_or_compute(dataset, method, params, random_state=random_state)
    Y = np.asarray(rec["embedding"])
    ex = explain_clusters(
        dataset.X, Y, dataset.y,
        feature_names=dataset.meta.get("feature_names"),
        top_features=top_features,
        random_state=random_state,
    )

    idx = subsample(dataset.n, max_points, random_state)
    scatter = {
        "index": idx.tolist(),
        "x": _round(Y[idx, 0]),
        "y": _round(Y[idx, 1]),
        "cluster": ex["assignment"][idx].tolist(),
        "reliability": [round(float(v), 3) for v in ex["reliability"][idx]],
        "core": [round(float(v), 4) for v in ex["core"][idx]],
    }
    if dataset.y is not None:
        scatter["label"] = [_plain(v) for v in dataset.y[idx]]
    slots, other = label_palette(dataset.y)

    return {
        "showing": {"method": method, "params": params},
        "scatter": scatter,
        "clusters": ex["clusters"],
        "clusters_quality": ex["quality"],
        "features": feature_profile(dataset.X, ex["assignment"],
                                    dataset.meta.get("feature_names")),
        "relations": feature_relations(dataset.X, ex["assignment"],
                                       dataset.meta.get("feature_names")),
        "label_slots": slots,
        "label_other": other,
        "assignment": ex["assignment"],
    }


# ---------------------------------------------------------------------------
# The whole thing (static report)
# ---------------------------------------------------------------------------
def build_payload(
    dataset: Dataset,
    weights: dict[str, float],
    cache: EmbeddingCache,
    *,
    intent_text: str = "",
    candidates: Optional[Sequence[Config]] = None,
    recommended: Optional[Config] = None,
    selected_by: str = "grid_argmax",
    max_points: int = DEFAULT_MAX_POINTS,
    thumb_points: int = DEFAULT_THUMB_POINTS,
    top_features: int = 6,
    curves: Optional[dict] = None,
    random_state: int = 42,
    on_progress=None,
) -> dict:
    """Evaluate the candidate set, explain the winner, return a JSON payload."""
    configs = [(m, dict(p)) for m, p in
               (candidates if candidates is not None else select_candidates())]
    if recommended is not None:
        recommended = (recommended[0], dict(recommended[1]))
        if recommended not in configs:
            configs.append(recommended)

    # First pass: scores only. The winner decides the thumbnail colour key when
    # the data is unlabeled, so thumbnails are drawn in a second pass.
    records = []
    for i, (method, params) in enumerate(configs):
        if on_progress:
            on_progress(i + 1, len(configs), method, params)
        records.append(evaluate_config(dataset, method, params, weights, cache,
                                       random_state=random_state))

    if recommended is None:
        best = max(records, key=lambda r: r["reward"])
    else:
        m, p = recommended
        best = next(r for r in records if r["method"] == m and r["params"] == p)

    detail = explain_config(dataset, best["method"], best["params"], cache,
                            max_points=max_points, top_features=top_features,
                            random_state=random_state)

    tidx = subsample(dataset.n, thumb_points, random_state)
    colors = thumb_colors(dataset, tidx, detail["assignment"])
    for r in records:
        rec = cache.get_or_compute(dataset, r["method"], r["params"], random_state=random_state)
        E = np.asarray(rec["embedding"])
        r["thumb"] = {
            "x": _round(E[tidx, 0]),
            "y": _round(E[tidx, 1]),
            "cluster": colors["c"],
            "color_by": colors["by"],
        }

    payload = {
        "dataset": describe_dataset(dataset.X, dataset.y, dataset.name, dataset.meta),
        "intent": {"text": intent_text, "weights": weights},
        "best": {
            "method": best["method"],
            "params": best["params"],
            "metrics": best["metrics"],
            "reward": best["reward"],
            "selected_by": selected_by,
        },
        "candidates": sorted(records, key=lambda r: -r["reward"]),
        "scatter": detail["scatter"],
        "label_slots": detail["label_slots"],
        "label_other": detail["label_other"],
        "clusters": detail["clusters"],
        "clusters_quality": detail["clusters_quality"],
    }
    if curves:
        payload["curves"] = curves
    return payload


def curves_from_transfer(results: dict) -> Optional[dict]:
    """Turn `scripts/evaluate_transfer.py` output into best-so-far curves.

    Averages over seeds so the panel shows one line per searcher.
    """
    runs = results.get("runs") or []
    if not runs:
        return None
    labels = {"rl": "RL policy", "bo": "BO (TPE)", "random": "Random search"}
    series = []
    for key in ("rl", "bo", "random"):
        curves = [r[key]["curve"] for r in runs if key in r and r[key].get("curve")]
        if not curves:
            continue
        length = min(len(c) for c in curves)
        avg = np.mean([c[:length] for c in curves], axis=0)
        series.append({"name": key, "label": labels[key],
                       "values": [round(float(v), 4) for v in avg]})
    if not series:
        return None
    return {"budget": results.get("budget"), "holdout": results.get("holdout"), "series": series}


def _plain(v):
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return str(v)
