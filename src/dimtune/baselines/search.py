"""Baselines: random search and Bayesian optimization (Optuna TPE).

Evaluation protocol (docs/PLAN.md §5): every searcher gets the same budget
B of metric evaluations on the *held-out* dataset; compare best-so-far
reward curves against the RL policy.
"""
from __future__ import annotations

from typing import Any

import numpy as np

from ..cache import EmbeddingCache
from ..data import Dataset
from ..dr.methods import SEARCH_SPACES, neighbor_configs
from ..metrics import weighted_reward


def _evaluate(cache: EmbeddingCache, ds: Dataset, method: str, params: dict,
              weights: dict[str, float]) -> float:
    rec = cache.get_or_compute(ds, method, params)
    return weighted_reward(rec["metrics"], weights)


def _all_configs() -> list[tuple[str, dict[str, Any]]]:
    out = []
    for method in SEARCH_SPACES:
        for params in neighbor_configs(method):
            out.append((method, params))
    return out


def random_search(
    ds: Dataset,
    weights: dict[str, float],
    cache: EmbeddingCache,
    budget: int = 20,
    random_state: int = 42,
) -> dict:
    """Uniform random over the full (method, params) grid."""
    rng = np.random.default_rng(random_state)
    configs = _all_configs()
    order = rng.permutation(len(configs))[:budget]
    history, best = [], (-np.inf, None)
    for i in order:
        method, params = configs[i]
        r = _evaluate(cache, ds, method, params, weights)
        if r > best[0]:
            best = (r, (method, params))
        history.append({"method": method, "params": params, "reward": r, "best": best[0]})
    return {"best_reward": best[0], "best_config": best[1], "history": history}


def bo_search(
    ds: Dataset,
    weights: dict[str, float],
    cache: EmbeddingCache,
    budget: int = 20,
    random_state: int = 42,
    warm_start: list[tuple[str, dict]] | None = None,
) -> dict:
    """Optuna TPE over (method, params). `warm_start` enqueues RL-suggested
    configs first — the hybrid mode from docs/PLAN.md §4."""
    try:
        import optuna
    except ImportError as e:  # pragma: no cover
        raise ImportError("pip install optuna") from e

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    history: list[dict] = []

    def objective(trial: "optuna.Trial") -> float:
        method = trial.suggest_categorical("method", list(SEARCH_SPACES))
        params = {
            pname: trial.suggest_categorical(f"{method}__{pname}", values)
            for pname, values in SEARCH_SPACES[method].items()
        }
        r = _evaluate(cache, ds, method, params, weights)
        history.append({"method": method, "params": params, "reward": r})
        return r

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=random_state),
    )
    for method, params in warm_start or []:
        study.enqueue_trial(
            {"method": method, **{f"{method}__{k}": v for k, v in params.items()}}
        )
    study.optimize(objective, n_trials=budget)

    best_trial = study.best_trial
    method = best_trial.params["method"]
    params = {
        k.split("__", 1)[1]: v
        for k, v in best_trial.params.items()
        if k.startswith(f"{method}__")
    }
    return {"best_reward": study.best_value, "best_config": (method, params), "history": history}
