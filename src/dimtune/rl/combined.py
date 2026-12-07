"""Recommended search pipeline (not yet wired into the API).

Default: 5 evaluations, no early stopping.
    1. evaluations 1-3: portfolio (no training)
    2. evaluations 4-5: RL v3 picks the next unvisited config

Optional "quick look" (pass `lam`): stop when no unvisited config has expected
gain >= lam * expected cost. Off by default because at lam >= 0.005 it ends
before the RL stage is ever reached.

Only step 2 is reinforcement learning. Measured as on par with the portfolio,
not better (experiments/COMBINED_REPORT.md).
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .cost import heuristic
from .pick import Scorer, features
from .portfolio import Prior

WARM = 3
MAX_EVALS = 5


def load_scorer(path) -> Scorer:
    model = Scorer()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return model.eval()


def combined_search(model: Scorer, prior: Prior, w: dict, evaluate: Callable[[int], float],
                    cost: np.ndarray, lam: float | None = None,
                    warm: int = WARM, max_evals: int = MAX_EVALS) -> list[dict]:
    """Run the pipeline. `evaluate(i)` runs config i and returns its reward under w.

    `prior` and `cost` (mean relative cost per config) must come from other
    datasets. `lam=None` (default) disables stopping. Returns one entry per evaluation:
    {config, reward, stage}; the recommendation is the entry with the best reward.
    """
    visited: list[int] = []
    observed: list[float] = []
    history: list[dict] = []
    while len(visited) < min(max_evals, len(cost)):
        if lam is not None and visited and heuristic(prior, cost, lam, visited).max() < 0:
            break
        if len(visited) < warm:
            stage, a = "portfolio", prior.next_config(visited)
        else:
            stage = "rl"
            F = features(prior, w, visited, observed, min(len(visited) / 10, 1.0))
            with torch.no_grad():
                q = model(torch.from_numpy(F)).numpy()
            q[visited] = -np.inf
            a = int(np.argmax(q))
        r = float(evaluate(a))
        visited.append(a)
        observed.append(r)
        history.append({"config": a, "reward": r, "stage": stage})
    return history
