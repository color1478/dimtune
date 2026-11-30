"""Sequential tuning environment over the discrete config grid.

Episode: from a start config, take up to T local moves (switch method / move
one parameter axis one grid step) or COMMIT (= STAY, ends the episode).

v2 reward (docs/DESIGN.md §5.1, §9-10) — why each piece:

    r_t = [ S(best_{t+1}) - S(best_t) ] - c        on a move
    r_t = 0, episode ends                          on COMMIT
    S(.) = intent-weighted quality, min-max normalized over this dataset's grid

* **best-so-far improvement**: the return telescopes to S(best_T) - S(start),
  exactly the best-so-far objective the searchers are scored on. v1 used
  R(s') - R(s) + best_R at the end, which telescopes to R_T - R_0 + best_R — the
  stray R_T rewards *ending* on a good config, and together with the forced
  moves of v1's mask made two-config oscillation the rational policy.
* **grid normalization**: v1 differences were in raw metric units, so a dataset
  whose grid spans 0.003 (iris) and one spanning 0.136 (digits) gave rewards
  45x apart and the large-range datasets dominated training. Rewards are a
  training signal only — the policy never needs them at inference, which is
  why normalizing by the (unknown-at-inference) grid range is allowed.
  `reward_norm="metric"` additionally min-max normalizes each metric before
  weighting (ablation flag: it changes what "w" means).
* **step cost c**: one evaluation is the unit of budget. Without a cost the
  improvement is never negative, so COMMIT could never be preferred.

The env is backed by the EmbeddingCache: with a precomputed grid every
`step()` is a pure lookup -> generating offline transitions is free.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..cache import EmbeddingCache
from ..data import Dataset
from ..dr.methods import DR_METHODS, SEARCH_SPACES, neighbor_configs
from ..metrics import weighted_reward
from ..metrics.quality import METRIC_NAMES
from .state import build_state, meta_features

# Action space (discrete):
#   0..len(DR_METHODS)-1 : switch to method i (default params)
#   then, for each of 2 parameter axes: -1 / +1 grid moves
#   last: STAY = commit to the current best and end the episode
_METHOD_ACTIONS = len(DR_METHODS)
_AXIS_ACTIONS = 4  # ax0-, ax0+, ax1-, ax1+
ACTIONS = _METHOD_ACTIONS + _AXIS_ACTIONS + 1
STAY = ACTIONS - 1

REWARD_NORMS = ("none", "grid", "metric")


def default_params(method: str) -> dict[str, Any]:
    """Middle of each grid axis as the default configuration."""
    return {p: vals[len(vals) // 2] for p, vals in SEARCH_SPACES[method].items()}


def all_configs() -> list[tuple[str, dict[str, Any]]]:
    return [(m, p) for m in SEARCH_SPACES for p in neighbor_configs(m)]


def _weighted_rows(M: np.ndarray, w: np.ndarray) -> np.ndarray:
    """weighted_reward() for every row of a metric matrix (NaN = metric
    unavailable, its weight redistributed — same rule as the scalar version)."""
    avail = ~np.isnan(M)
    W = np.where(avail, np.maximum(w, 0.0)[None, :], 0.0)
    tot = W.sum(axis=1, keepdims=True)
    W = np.where(tot > 0, W / np.where(tot > 0, tot, 1.0), avail / avail.sum(1, keepdims=True))
    return np.nansum(np.where(avail, M, 0.0) * W, axis=1)


class GridTuningEnv:
    def __init__(
        self,
        dataset: Dataset,
        weights: dict[str, float],
        cache: EmbeddingCache,
        horizon: int = 10,
        start: str | tuple[str, dict] = "pca",
        reward_norm: str = "none",
        step_cost: float = 0.0,
        interaction: bool = True,
        zero_meta: bool = False,
        seed: int | None = None,
        start_method: str | None = None,   # v1 alias of `start`
    ):
        if reward_norm not in REWARD_NORMS:
            raise ValueError(f"reward_norm must be one of {REWARD_NORMS}")
        self.dataset = dataset
        self.weights = weights
        self.cache = cache
        self.horizon = horizon
        self.start = start_method if start_method is not None else start
        self.reward_norm = reward_norm
        self.step_cost = step_cost
        self.interaction = interaction
        self.rng = np.random.default_rng(seed)
        phi = meta_features(dataset.X, dataset.y)
        self.phi = np.zeros_like(phi) if zero_meta else phi
        self._grid: tuple[list, dict, np.ndarray] | None = None
        self.reset()

    # ------------------------------------------------------------------
    def _metrics(self, method: str, params: dict) -> dict:
        if self._grid is not None:
            _, index, M = self._grid
            row = M[index[(method, _key(params))]]
            return {nm: (None if np.isnan(v) else float(v)) for nm, v in zip(METRIC_NAMES, row)}
        return self.cache.metrics_or_compute(self.dataset, method, params)

    def _build_grid(self) -> None:
        """Metric matrix of the whole grid — needed only to normalize the
        training reward, so inference-time envs never touch it."""
        configs = all_configs()
        index = {(m, _key(p)): i for i, (m, p) in enumerate(configs)}
        M = np.full((len(configs), len(METRIC_NAMES)), np.nan)
        for i, (m, p) in enumerate(configs):
            met = self.cache.metrics_or_compute(self.dataset, m, p)
            M[i] = [np.nan if met.get(nm) is None else met[nm] for nm in METRIC_NAMES]
        self._grid = (configs, index, M)

    def _prepare_norm(self) -> None:
        """Per-episode (w changes per episode) normalizer for the score S."""
        self._norm = None
        if self.reward_norm == "none":
            return
        if self._grid is None:
            self._build_grid()
        _, _, M = self._grid
        if self.reward_norm == "metric":
            lo_m, hi_m = np.nanmin(M, 0), np.nanmax(M, 0)
            span_m = np.where(hi_m - lo_m > 1e-12, hi_m - lo_m, 1.0)
            M = (M - lo_m) / span_m
        else:
            lo_m, span_m = None, None
        w = np.array([self.weights.get(nm, 0.0) for nm in METRIC_NAMES], dtype=np.float64)
        scores = _weighted_rows(M, w)
        lo, hi = float(scores.min()), float(scores.max())
        self._norm = (lo_m, span_m, lo, max(hi - lo, 1e-12))

    def score(self, metrics: dict) -> float:
        """S(config): the training signal (normalized) — R when reward_norm='none'."""
        if self._norm is None:
            return weighted_reward(metrics, self.weights)
        lo_m, span_m, lo, span = self._norm
        if lo_m is not None:
            metrics = {nm: (None if metrics.get(nm) is None
                            else (metrics[nm] - lo_m[i]) / span_m[i])
                       for i, nm in enumerate(METRIC_NAMES)}
        return (weighted_reward(metrics, self.weights) - lo) / span

    def _evaluate(self) -> tuple[float, float]:
        met = self._metrics(self.method, self.params)
        return weighted_reward(met, self.weights), self.score(met)

    def _state(self) -> np.ndarray:
        return build_state(
            self.phi, self.weights, self.method, self.params,
            self.R, self.t / self.horizon, best_reward=self.best_R,
            interaction=self.interaction,
        )

    # ------------------------------------------------------------------
    def reset(self, start: str | tuple[str, dict] | None = None) -> np.ndarray:
        """`start`: a method name (its default config), 'random' (uniform over
        the grid — v2 training default, so the policy is not anchored to the
        PCA neighbourhood), or an explicit (method, params)."""
        start = self.start if start is None else start
        if start == "random":
            configs = all_configs()
            self.method, params = configs[int(self.rng.integers(len(configs)))]
            self.params = dict(params)
        elif isinstance(start, tuple):
            self.method, self.params = start[0], dict(start[1])
        else:
            self.method, self.params = start, default_params(start)
        self._prepare_norm()
        self.t = 0
        self.done = False
        self.R, s = self._evaluate()
        self.best_R, self.best_S = self.R, s
        self.best_config = (self.method, dict(self.params))
        return self._state()

    def action_mask(self) -> np.ndarray:
        """True for valid actions. Moves that cannot change the config are
        masked (parameter moves on PCA, pushing past an axis end, switching to
        the default config you are standing on) — v1's no-op loop on PCA.

        STAY (commit) is always valid. v1 masked STAY whenever any move existed,
        which forced a policy already on its best config to keep walking and
        ping-pong between two neighbours (experiments/FINDINGS.md).
        """
        mask = np.ones(ACTIONS, dtype=bool)
        for a in range(STAY):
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
        return mask

    def step(self, action: int) -> tuple[np.ndarray, float, bool, dict]:
        assert 0 <= action < ACTIONS
        assert not self.done, "episode is over — call reset()"
        info = {"committed": action == STAY}
        if action == STAY:
            self.done = True
            info.update(best=self.best_config, best_R=self.best_R)
            return self._state(), 0.0, True, info

        if action < _METHOD_ACTIONS:
            self.method = DR_METHODS[action]
            self.params = default_params(self.method)
        else:
            ax, direction = divmod(action - _METHOD_ACTIONS, 2)
            direction = -1 if direction == 0 else +1
            space = list(SEARCH_SPACES[self.method].items())
            if ax < len(space):
                pname, values = space[ax]
                i = values.index(self.params[pname])
                self.params[pname] = values[int(np.clip(i + direction, 0, len(values) - 1))]

        self.R, s = self._evaluate()
        reward = max(0.0, s - self.best_S) - self.step_cost
        if self.R > self.best_R:
            self.best_R = self.R
            self.best_config = (self.method, dict(self.params))
        self.best_S = max(self.best_S, s)

        self.t += 1
        self.done = self.t >= self.horizon
        info.update(best=self.best_config, best_R=self.best_R)
        return self._state(), reward, self.done, info


def _key(params: dict) -> tuple:
    return tuple(sorted(params.items()))


def collect_offline_transitions(
    datasets: list[Dataset],
    cache: EmbeddingCache,
    n_episodes_per_dataset: int = 30,
    horizon: int = 10,
    random_state: int = 42,
    start: str = "random",
    reward_norm: str = "grid",
    step_cost: float = 0.01,
    stay_prob: float = 0.1,
    interaction: bool = True,
    zero_meta: bool = False,
) -> list[tuple[np.ndarray, int, float, np.ndarray, bool]]:
    """Synthesize an offline RL dataset by random behavior on the cached grid.

    Intent weights are randomized per episode (Dirichlet) so the learned
    policy is *goal-conditioned* on w. Starts are random by default (v2) so
    the data covers the whole grid, not just walks out of PCA. COMMIT is taken
    with probability `stay_prob` per step — uniform over all valid actions
    would end most episodes within a few steps.
    """
    rng = np.random.default_rng(random_state)
    transitions = []
    for ds in datasets:
        # one env per dataset: meta_features(X) and the grid matrix are
        # episode-invariant and by far the most expensive part of construction
        env = GridTuningEnv(ds, {m: 1.0 for m in METRIC_NAMES}, cache, horizon=horizon,
                            start=start, reward_norm=reward_norm, step_cost=step_cost,
                            interaction=interaction, zero_meta=zero_meta,
                            seed=int(rng.integers(2**31)))
        for _ in range(n_episodes_per_dataset):
            w_vec = rng.dirichlet(np.ones(len(METRIC_NAMES)))
            env.weights = dict(zip(METRIC_NAMES, w_vec.tolist()))
            s = env.reset()
            done = False
            while not done:
                moves = np.flatnonzero(env.action_mask()[:STAY])
                a = STAY if (rng.random() < stay_prob or moves.size == 0) \
                    else int(rng.choice(moves))
                s2, r, done, _ = env.step(a)
                transitions.append((s, a, r, s2, done))
                s = s2
    return transitions
