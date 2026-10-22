"""Full leave-one-dataset-out (LODO) transfer evaluation over every cached dataset.

`evaluate_transfer.py` answers "how does the policy do on *one* holdout with
*uniform* intent" — this script answers the milestone-M2 question properly:

  * every cached dataset takes a turn as the holdout (policy retrained on the rest),
  * evaluation runs under several *intent profiles* (the policy is goal-conditioned
    on w, so a single policy per holdout serves all profiles),
  * curves are reduced to sample-efficiency numbers that survive a small grid:
    normalized regret (min-max over the holdout's own grid for that intent),
    steps-to-95%/99% of the normalized range, and normalized best-so-far AUC,
  * the manual-tuning baseline of PLAN.md G2 (per-method default params) is
    scored from the same cache, so "x% over manual" is finally a number.

Usage:
    python scripts/evaluate_lodo.py                     # all 9 datasets, ~45 min
    python scripts/evaluate_lodo.py --holdouts wine har # subset
    python scripts/evaluate_lodo.py --skip-training     # reuse models/lodo/*.pt

Outputs:
    models/lodo/cql_no_<holdout>_s<seed>.pt   (reused on rerun)
    experiments/lodo_results.json
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from dimtune.baselines import bo_search, random_search
from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.dr.methods import SEARCH_SPACES, neighbor_configs
from dimtune.metrics import weighted_reward
from dimtune.metrics.quality import METRIC_NAMES
from dimtune.rl.agent import DiscreteCQLAgent
from dimtune.rl.env import ACTIONS, GridTuningEnv, collect_offline_transitions, default_params
from dimtune.rl.state import STATE_DIM

ALL_DATASETS = [
    "iris", "wine", "breast_cancer", "digits",
    "optdigits", "satimage", "texture", "har", "mnist",
]

# Intent profiles: the policy is conditioned on w, so these probe whether one
# policy really serves different user intents (the system's core claim).
INTENT_PROFILES: dict[str, dict[str, float]] = {
    "uniform": {m: 0.25 for m in METRIC_NAMES},
    "cluster": {"knn_accuracy": 0.4, "trustworthiness": 0.3,
                "continuity": 0.2, "distance_correlation": 0.1},
    "local":   {"trustworthiness": 0.4, "continuity": 0.4,
                "knn_accuracy": 0.1, "distance_correlation": 0.1},
    "global":  {"distance_correlation": 0.5, "continuity": 0.2,
                "trustworthiness": 0.2, "knn_accuracy": 0.1},
}


def grid_rewards(ds, weights, cache) -> list[tuple[str, dict, float]]:
    """Reward of every config on the holdout's grid (pure cache lookups)."""
    out = []
    for method in SEARCH_SPACES:
        for params in neighbor_configs(method):
            rec = cache.get_or_compute(ds, method, params)
            out.append((method, params, weighted_reward(rec["metrics"], weights)))
    return out


def manual_baseline(ds, weights, cache) -> dict:
    """PLAN.md G2 manual-tuning baseline: each method at its default params.

    `best_default` is a generous manual analyst (tries all three methods at
    defaults, keeps the best); `pca_default` is the typical non-expert choice.
    """
    per_method = {}
    for method in SEARCH_SPACES:
        rec = cache.get_or_compute(ds, method, default_params(method))
        per_method[method] = weighted_reward(rec["metrics"], weights)
    return {
        "per_method": per_method,
        "best_default": max(per_method.values()),
        "pca_default": per_method["pca"],
    }


def curve_stats(curve: list[float], lo: float, hi: float, budget: int) -> dict:
    """Reduce a best-so-far curve to sample-efficiency numbers.

    Normalization is min-max over the holdout's own grid for this intent —
    raw rewards cluster near 0.9, so '99% of optimum' is nearly free while
    '95% of the normalized range' actually separates searchers.
    """
    span = max(hi - lo, 1e-12)
    norm = [(min(v, hi) - lo) / span for v in curve]
    norm = norm + [norm[-1]] * (budget - len(norm))  # pad if ended early

    def steps_to(threshold: float):
        for i, v in enumerate(norm):
            if v >= threshold:
                return i + 1  # 1-indexed evaluation count
        return None

    return {
        "final_norm": norm[budget - 1],
        "auc_norm": float(np.mean(norm[:budget])),
        "steps_to_95": steps_to(0.95),
        "steps_to_99": steps_to(0.99),
    }


def rl_rollout(ds, weights, cache, policy_path: str, budget: int) -> dict:
    agent = DiscreteCQLAgent(STATE_DIM, ACTIONS)
    agent.load(policy_path)
    env = GridTuningEnv(ds, weights, cache, horizon=budget)
    s = env.reset()
    curve = [float(env.best_R)]
    visited = [(env.method, dict(env.params), float(env.R))]
    done = False
    while not done:
        s, _, done, info = env.step(agent.act(s, env.action_mask()))
        curve.append(float(info["best_R"]))
        visited.append((env.method, dict(env.params), float(env.R)))
    return {"best_reward": float(info["best_R"]), "best_config": info["best"],
            "curve": curve[:budget], "visited": visited}


def hybrid_rollout(ds, weights, cache, policy_path: str, budget: int,
                   rl_steps: int = 5, warm_k: int = 2, random_state: int = 0) -> dict:
    """RL warm-start -> BO hybrid (PLAN.md §4 risk fallback).

    The policy spends `rl_steps` of the budget walking the grid; its top-k
    distinct configs seed BO, which spends the rest. The seeded trials
    re-evaluate cached configs, so their cost is honest — they count
    against BO's share of the budget.
    """
    rl = rl_rollout(ds, weights, cache, policy_path, rl_steps)
    seen: dict[str, tuple] = {}
    for method, params, r in rl["visited"][:rl_steps]:
        seen[f"{method}:{sorted(params.items())}"] = (r, method, params)
    top = sorted(seen.values(), key=lambda t: -t[0])[:warm_k]
    bo = bo_search(ds, weights, cache, budget=budget - rl_steps,
                   random_state=random_state,
                   warm_start=[(m, p) for _, m, p in top])
    bo_curve = np.maximum.accumulate(
        [h["reward"] for h in bo["history"]]).tolist()
    curve = rl["curve"][:rl_steps]
    best_so_far = curve[-1]
    curve += [max(best_so_far, v) for v in bo_curve]
    best_reward = curve[-1]
    best_config = (rl["best_config"] if rl["best_reward"] >= bo["best_reward"]
                   else bo["best_config"])
    return {"best_reward": float(best_reward), "best_config": best_config,
            "curve": curve[:budget]}


def train_policy(holdout: str, datasets_by_name: dict, cache, seed: int,
                 episodes: int, horizon: int, updates: int, alpha: float,
                 out_path: Path) -> None:
    train_sets = [ds for name, ds in datasets_by_name.items() if name != holdout]
    transitions = collect_offline_transitions(
        train_sets, cache, n_episodes_per_dataset=episodes,
        horizon=horizon, random_state=seed,
    )
    agent = DiscreteCQLAgent(STATE_DIM, ACTIONS, alpha=alpha, seed=seed)
    agent.train_offline(transitions, n_updates=updates, seed=seed)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    agent.save(str(out_path))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdouts", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--cache", default="cache_store")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--search-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--updates", type=int, default=30000)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--skip-training", action="store_true",
                    help="reuse existing models/lodo/*.pt")
    ap.add_argument("--out", default="experiments/lodo_results.json")
    args = ap.parse_args()

    cache = EmbeddingCache(args.cache)
    print("loading datasets ...", flush=True)
    datasets_by_name = {n: load_dataset(n) for n in ALL_DATASETS}

    results = {
        "protocol": {
            "budget": args.budget, "train_seeds": args.train_seeds,
            "search_seeds": args.search_seeds, "episodes_per_dataset": args.episodes,
            "horizon": args.horizon, "updates": args.updates, "alpha": args.alpha,
            "intents": INTENT_PROFILES, "datasets": ALL_DATASETS,
        },
        "holdouts": {},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for holdout in args.holdouts:
        t0 = time.time()
        ds = datasets_by_name[holdout]
        print(f"\n=== holdout: {holdout} ===", flush=True)

        # 1) policies (one per training seed, shared across intents)
        policy_paths = []
        for seed in args.train_seeds:
            p = Path(f"models/lodo/cql_no_{holdout}_s{seed}.pt")
            if not (args.skip_training and p.exists()):
                print(f"  training seed {seed} ...", flush=True)
                train_policy(holdout, datasets_by_name, cache, seed,
                             args.episodes, args.horizon, args.updates,
                             args.alpha, p)
            policy_paths.append(p)

        # 2) evaluation per intent profile
        holdout_res = {}
        for intent_name, weights in INTENT_PROFILES.items():
            grid = grid_rewards(ds, weights, cache)
            rewards = [r for _, _, r in grid]
            lo, hi = float(min(rewards)), float(max(rewards))
            opt_method, opt_params, _ = max(grid, key=lambda t: t[2])
            manual = manual_baseline(ds, weights, cache)

            runs = {"random": [], "bo": [], "rl": [], "hybrid": []}
            for seed in args.search_seeds:
                rnd = random_search(ds, weights, cache, budget=args.budget,
                                    random_state=seed)
                curve = [h["best"] for h in rnd["history"]]
                runs["random"].append({
                    "seed": seed, "best_reward": rnd["best_reward"],
                    "best_config": rnd["best_config"], "curve": curve,
                    **curve_stats(curve, lo, hi, args.budget)})

                bo = bo_search(ds, weights, cache, budget=args.budget,
                               random_state=seed)
                curve = np.maximum.accumulate(
                    [h["reward"] for h in bo["history"]]).tolist()
                runs["bo"].append({
                    "seed": seed, "best_reward": bo["best_reward"],
                    "best_config": bo["best_config"], "curve": curve,
                    **curve_stats(curve, lo, hi, args.budget)})

            for seed, p in zip(args.train_seeds, policy_paths):
                rl = rl_rollout(ds, weights, cache, str(p), args.budget)
                rl.pop("visited")
                runs["rl"].append({
                    "train_seed": seed, **rl,
                    **curve_stats(rl["curve"], lo, hi, args.budget)})

                hyb = hybrid_rollout(ds, weights, cache, str(p), args.budget,
                                     random_state=seed)
                runs["hybrid"].append({
                    "train_seed": seed, **hyb,
                    **curve_stats(hyb["curve"], lo, hi, args.budget)})

            holdout_res[intent_name] = {
                "grid_optimum": {"reward": hi, "config": [opt_method, opt_params]},
                "grid_min": lo,
                "manual": manual,
                "runs": runs,
            }
            rl_best = max(r["best_reward"] for r in runs["rl"])
            print(f"  [{intent_name:8s}] opt={hi:.4f}  "
                  f"rl_best={rl_best:.4f}  "
                  f"manual_best={manual['best_default']:.4f}  "
                  f"pca={manual['pca_default']:.4f}", flush=True)

        results["holdouts"][holdout] = holdout_res
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1, default=str)
        print(f"  done in {time.time() - t0:.0f}s -> {out_path}", flush=True)

    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
