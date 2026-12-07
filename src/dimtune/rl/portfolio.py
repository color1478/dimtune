"""Portfolio search: config sequences transferred from previously cached datasets.

No training. A `Prior` holds the cached score of every config on the *source*
datasets under one intent w; the dataset being tuned must not be among them.

    portfolio  greedy set cover: each pick adds the most to the mean
               best-so-far quality over the source datasets
    adaptive   same criterion, but source datasets whose score pattern matches
               what was observed on the new dataset get more weight
"""
from __future__ import annotations

import numpy as np


class Prior:
    def __init__(self, grids: list, weights: dict[str, float]):
        self.R = np.stack([g.rewards(weights) for g in grids])    # (datasets, configs) raw
        self.Q = np.stack([g.quality(weights) for g in grids])    # grid-normalized

    def similarity(self, visited: list[int], observed: list[float]) -> np.ndarray:
        """Weight per source dataset from the centred scores of visited configs.
        Uniform until two observations exist (one has no pattern to compare)."""
        n = len(self.R)
        if len(visited) < 2:
            return np.full(n, 1.0 / n)
        obs = np.asarray(observed, dtype=np.float64)
        src = self.R[:, visited]
        diff = (src - src.mean(1, keepdims=True)) - (obs - obs.mean())
        mse = (diff ** 2).mean(1)
        z = -mse / (np.median(mse) + 1e-8)
        s = np.exp(z - z.max())
        return s / s.sum()

    def gain(self, visited: list[int], sim: np.ndarray) -> np.ndarray:
        """Expected increase of best-so-far quality for every config."""
        cur = self.Q[:, visited].max(1) if visited else np.zeros(len(self.Q))
        return sim @ np.maximum(self.Q - cur[:, None], 0.0)

    def next_config(self, visited: list[int], observed: list[float] | None = None) -> int:
        """Greedy pick among unvisited configs; adaptive when `observed` is given."""
        n = len(self.Q)
        sim = (np.full(n, 1.0 / n) if observed is None
               else self.similarity(visited, observed))
        # tie-break (all sources already solved): highest weighted mean quality
        score = self.gain(visited, sim) + 1e-6 * (sim @ self.Q)
        score[visited] = -np.inf
        return int(np.argmax(score))


def portfolio_search(prior: Prior, rewards: np.ndarray, budget: int,
                     adaptive: bool = False) -> list[int]:
    """Visit order on a new dataset. `rewards[i]` is read only after config i
    has been picked (it stands for running that config)."""
    visited: list[int] = []
    for _ in range(min(budget, len(rewards))):
        obs = [float(rewards[i]) for i in visited] if adaptive else None
        visited.append(prior.next_config(visited, obs))
    return visited


__all__ = ["Prior", "portfolio_search"]
