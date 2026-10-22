"""Sequential tuning environment over the discrete config grid.

Episode: starting from a default config, take T local moves
(switch method / move one parameter axis one grid step / stay).
Reward: improvement in the intent-weighted quality R (potential-based),
so absolute metric scales across datasets don't hurt transfer.

The env is backed by the EmbeddingCache: with a precomputed grid every
`step()` is a pure lookup -> generating offline transitions is free.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..cache import EmbeddingCache
from ..data import Dataset
from ..dr.methods import DR_METHODS, SEARCH_SPACES
from ..metrics import weighted_reward
from .state import build_state, meta_features

# Action space (discrete):
#   0..len(DR_METHODS)-1 : switch to method i (default params)
#   then, for each of 2 parameter axes: -1 / +1 grid moves
#   last: stay (no-op / commit)
_METHOD_ACTIONS = len(DR_METHODS)
_AXIS_ACTIONS = 4  # ax0-, ax0+, ax1-, ax1+
ACTIONS = _METHOD_ACTIONS + _AXIS_ACTIONS + 1
STAY = ACTIONS - 1


def default_params(method: str) -> dict[str, Any]:
    """Middle of each grid axis as the default configuration."""
    return {p: vals[len(vals) // 2] for p, vals in SEARCH_SPACES[method].items()}


class GridTuningEnv:
    def __init__(
        self,
        dataset: Dataset,
        weights: dict[str, float],
        cache: EmbeddingCache,
        horizon: int = 10,
        start_method: str = "pca",
    ):
        self.dataset = dataset
        self.weights = weights
        self.cache = cache
        self.horizon = horizon
        self.start_method = start_method
        self.phi = meta_features(dataset.X, dataset.y)
        self.reset()

    # ------------------------------------------------------------------
    def _evaluate(self) -> float:
        rec = self.cache.get_or_compute(self.dataset, self.method, self.params)
        return weighted_reward(rec["metrics"], self.weights)

    def _state(self) -> np.ndarray:
        return build_state(
            self.phi, self.weights, self.method, self.params,
            self.R, self.t / self.horizon,
        )

    # ------------------------------------------------------------------
    def reset(self) -> np.ndarray:
        self.method = self.start_method
        self.params = default_params(self.method)
        self.t = 0
        self.R = self._evaluate()
        self.best_R = self.R
        self.best_config = (self.method, dict(self.params))
        return self._state()

    def action_mask(self) -> np.ndarray:
        """True for actions that actually change the config (STAY always valid).

        Without this, a policy can burn its whole budget on no-ops — e.g.
        parameter moves while on PCA (which has no parameters), or pushing
        past the end of a grid axis. Masking them at *both* data collection
        and inference keeps the offline data informative and the rollout
        honest.
        """
        mask = np.ones(ACTIONS, dtype=bool)
        for a in range(ACTIONS - 1):
            if a < _METHOD_ACTIONS:
                m = DR_METHODS[a]
                if m == self.method and self.params == default_params(m):
                    mask[a] = False           # switching to where we already are
            else:
                ax, direction = divmod(a - _METHOD_ACTIONS, 2)
                direction = -1 if direction == 0 else +1
                space = list(SEARCH_SPACES[self.method].items())
                if ax >= len(space):
                    mask[a] = False           # this method has no such axis
                else:
                    pname, values = space[ax]
                    i = values.index(self.params[pname])
                    if not (0 <= i + direction < len(values)):
                        mask[a] = False       # already at the end of the axis
        # STAY only when nothing else is possible: the env reports best-so-far,
        # so spending a budget step on "do nothing" can never help.
        if mask[:STAY].any():
            mask[STAY] = False
        return mask

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        assert 0 <= action < ACTIONS
        if action < _METHOD_ACTIONS:
            self.method = DR_METHODS[action]
            self.params = default_params(self.method)
        elif action < _METHOD_ACTIONS + _AXIS_ACTIONS:
            ax, direction = divmod(action - _METHOD_ACTIONS, 2)
            direction = -1 if direction == 0 else +1
            space = list(SEARCH_SPACES[self.method].items())
            if ax < len(space):
                pname, values = space[ax]
                i = values.index(self.params[pname])
                self.params[pname] = values[int(np.clip(i + direction, 0, len(values) - 1))]
        # STAY: no config change

        new_R = self._evaluate()
        reward = new_R - self.R          # potential-based improvement
        self.R = new_R
        if new_R > self.best_R:
            self.best_R = new_R
            self.best_config = (self.method, dict(self.params))

        self.t += 1
        done = self.t >= self.horizon
        if done:
            reward += self.best_R        # terminal bonus: quality achieved
        return self._state(), reward, done, {"best": self.best_config, "best_R": self.best_R}


def collect_offline_transitions(
    datasets: list[Dataset],
    cache: EmbeddingCache,
    n_episodes_per_dataset: int = 30,
    horizon: int = 10,
    random_state: int = 42,
) -> list[tuple[np.ndarray, int, float, np.ndarray, bool]]:
    """Synthesize an offline RL dataset by random behavior on the cached grid.

    Intent weights are randomized per episode (Dirichlet) so the learned
    policy is *goal-conditioned* on w.
    """
    from ..metrics.quality import METRIC_NAMES

    rng = np.random.default_rng(random_state)
    transitions = []
    for ds in datasets:
        # one env per dataset: meta_features(X) is episode-invariant and is by
        # far the most expensive part of env construction on large datasets
        env = GridTuningEnv(ds, {m: 1.0 for m in METRIC_NAMES}, cache, horizon=horizon)
        for _ in range(n_episodes_per_dataset):
            w_vec = rng.dirichlet(np.ones(len(METRIC_NAMES)))
            env.weights = dict(zip(METRIC_NAMES, w_vec.tolist()))
            s = env.reset()
            done = False
            while not done:
                a = int(rng.choice(np.flatnonzero(env.action_mask())))
                s2, r, done, _ = env.step(a)
                transitions.append((s, a, r, s2, done))
                s = s2
    return transitions
