"""Grid-level quantities behind the intent claims (DimTune.pptx §2-3, §7, §11, §13).

Everything here is computed from the cached metric grid of one dataset, so it
is exact (no search noise) and cheap. The same functions serve the evaluation
script (`scripts/evaluate_intent.py`) and, later, the studio's "목적별 대안" /
"교차 손실 행렬" panels — one definition for the report and the screen.

Vocabulary
    w*      the user's true intent (metric weights) — used only for scoring
    ŵ       the weights the system works with (extracted from a sentence,
            uniform when the intent is unknown, or w* itself for the oracle)
    q_w(c)  grid-normalized quality of config c under w:
            (R_w(c) - min_grid R_w) / (max_grid R_w - min_grid R_w), in [0, 1]
"""
from __future__ import annotations

import numpy as np

from ..dr.methods import SEARCH_SPACES
from ..metrics.quality import METRIC_NAMES
from ..rl.env import _weighted_rows, all_configs, default_params


def config_key(method: str, params: dict) -> tuple:
    return (method, tuple(sorted(params.items())))


class GridView:
    """Metric matrix of a dataset's whole config grid + vectorized scoring."""

    def __init__(self, dataset, cache):
        self.configs = all_configs()
        self.index = {config_key(m, p): i for i, (m, p) in enumerate(self.configs)}
        M = np.full((len(self.configs), len(METRIC_NAMES)), np.nan)
        for i, (m, p) in enumerate(self.configs):
            met = cache.metrics_or_compute(dataset, m, p)
            M[i] = [np.nan if met.get(nm) is None else met[nm] for nm in METRIC_NAMES]
        self.M = M

    def rewards(self, w: dict[str, float]) -> np.ndarray:
        """R_w for every config — same weighting rule as metrics.weighted_reward."""
        vec = np.array([w.get(nm, 0.0) for nm in METRIC_NAMES], dtype=np.float64)
        return _weighted_rows(self.M, vec)

    def quality(self, w: dict[str, float]) -> np.ndarray:
        """q_w for every config (grid min-max normalized)."""
        r = self.rewards(w)
        lo, hi = float(r.min()), float(r.max())
        return (r - lo) / max(hi - lo, 1e-12)

    def idx(self, method: str, params: dict) -> int:
        return self.index[config_key(method, params)]

    def argmax(self, w: dict[str, float], among: list[int] | None = None) -> int:
        """Config the system would pick under w — from the whole grid, or from
        the evaluated subset `among` (first max wins, as in the searchers)."""
        r = self.rewards(w)
        if among is None:
            return int(np.argmax(r))
        return max(among, key=lambda i: (r[i], -among.index(i)))

    def defaults(self, methods: list[str] | None = None) -> list[int]:
        """Each method at its default params (the manual-tuning baseline)."""
        return [self.idx(m, default_params(m)) for m in (methods or list(SEARCH_SPACES))]


def cross_loss(grid: GridView, intents: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """loss[target][source] = 1 - q_target(grid optimum of source).

    "목적을 바꿔 쓸 때의 손실": the user wants `target` but gets the config that
    is best for `source`. The diagonal is 0 by construction.
    """
    opt = {name: grid.argmax(w) for name, w in intents.items()}
    q = {name: grid.quality(w) for name, w in intents.items()}
    return {t: {s: float(1.0 - q[t][opt[s]]) for s in intents} for t in intents}


def distinct_optima(grid: GridView, intents: dict[str, dict[str, float]]) -> int:
    """How many different configs are optimal across the intents (1..len(intents))."""
    return len({grid.argmax(w) for w in intents.values()})


__all__ = ["GridView", "config_key", "cross_loss", "distinct_optima"]
