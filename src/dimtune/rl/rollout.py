"""Running a trained policy: pure RL rollout and the RL warm-start -> BO hybrid.

Shared by the evaluation scripts and the API so both measure the same thing.
Budget is counted in *evaluations* (cache lookups or DR runs): the start config
costs one, every move costs one, COMMIT costs nothing and ends the walk.
"""
from __future__ import annotations

import json

from ..cache import EmbeddingCache
from ..data import Dataset
from .env import GridTuningEnv


def rl_rollout(agent, ds: Dataset, weights: dict, cache: EmbeddingCache, budget: int,
               start="pca", seed: int | None = None, stop_on_revisit: bool = False) -> dict:
    """Greedy masked walk. `curve[i]` = best raw R after i+1 evaluations; it is
    shorter than `budget` when the policy commits early (callers pad it flat).

    `stop_on_revisit` cuts the walk at the first config seen before — a
    display-only safeguard (studio path); evaluation leaves it off.
    """
    # the state must be built exactly as in training — both flags travel in
    # the checkpoint meta (a no-meta ablation policy is rolled out with phi = 0)
    meta = getattr(agent, "meta", {}) or {}
    env = GridTuningEnv(ds, weights, cache, horizon=max(1, budget - 1), start=start,
                        interaction=meta.get("interaction", True),
                        zero_meta=meta.get("zero_meta", False), seed=seed)
    s = env.reset()
    curve = [float(env.best_R)]
    visited = [(env.method, dict(env.params), float(env.R))]
    seen = {_key(env.method, env.params)}
    committed = converged = False
    while budget > 1 and not env.done:
        s, _, done, info = env.step(agent.act(s, env.action_mask()))
        if info["committed"]:
            committed = True
            break
        if stop_on_revisit and _key(env.method, env.params) in seen:
            converged = True
            break
        seen.add(_key(env.method, env.params))
        curve.append(float(env.best_R))
        visited.append((env.method, dict(env.params), float(env.R)))
    return {"best_reward": float(env.best_R), "best_config": env.best_config,
            "curve": curve[:budget], "visited": visited,
            "committed": committed, "converged": converged or committed}


def hybrid_search(agent, ds: Dataset, weights: dict, cache: EmbeddingCache, budget: int,
                  rl_steps: int = 5, warm_k: int = 2, start="pca",
                  seed: int | None = None, random_state: int = 0) -> dict:
    """RL walk (at most `rl_steps` evaluations, fewer if it commits) -> its
    top-k distinct configs seed Optuna TPE, which spends the rest.

    The seeded trials re-evaluate cached configs, so their cost is honest —
    they count against BO's share of the budget (same rule as the M2 runs).
    """
    from ..baselines import bo_search

    rl = rl_rollout(agent, ds, weights, cache, min(rl_steps, budget), start=start, seed=seed)
    used = len(rl["curve"])
    seen: dict[str, tuple] = {}
    for method, params, r in rl["visited"][:used]:
        seen[_key(method, params)] = (r, method, params)
    top = sorted(seen.values(), key=lambda t: -t[0])[:warm_k]
    curve = list(rl["curve"])
    best_reward, best_config = rl["best_reward"], rl["best_config"]
    bo_history: list[dict] = []
    if budget - used > 0:
        bo = bo_search(ds, weights, cache, budget=budget - used, random_state=random_state,
                       warm_start=[(m, p) for _, m, p in top])
        bo_history = bo["history"]
        best_so_far = curve[-1]
        for h in bo_history:
            best_so_far = max(best_so_far, h["reward"])
            curve.append(best_so_far)
        if bo["best_reward"] > best_reward:
            best_reward, best_config = bo["best_reward"], bo["best_config"]
    return {"best_reward": float(best_reward), "best_config": best_config,
            "curve": curve[:budget], "rl": rl, "bo_history": bo_history}


def pad(curve: list[float], budget: int) -> list[float]:
    return list(curve) + [curve[-1]] * (budget - len(curve))


def _key(method: str, params: dict) -> str:
    return method + ":" + json.dumps(params, sort_keys=True)


__all__ = ["rl_rollout", "hybrid_search", "pad"]
