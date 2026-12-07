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

v2 (docs/DESIGN.md §9-10): policies are trained in the v2 env (COMMIT action,
grid-normalized best-so-far reward with a step cost, random starts, scaled
phi + w (x) phi) and evaluated from a *random* start by default — seeded per
search seed, so RL's first evaluation is drawn from the same distribution as
random search's. `--eval-start pca` reproduces the v1 product path.

Usage:
    python scripts/evaluate_lodo.py                     # all 9 datasets
    python scripts/evaluate_lodo.py --holdouts wine har # subset
    python scripts/evaluate_lodo.py --skip-training     # reuse models/lodo_v2/*.pt
    python scripts/evaluate_lodo.py --datasets iris wine breast_cancer digits

Outputs:
    models/lodo_v2/cql_no_<holdout>_s<seed>.pt   (reused on rerun)
    experiments/lodo_results_v2.json             (v1 results are left untouched)
"""
from __future__ import annotations

import argparse
import sys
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
from dimtune.rl.env import default_params
from dimtune.rl.rollout import hybrid_search, pad, rl_rollout
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling train_cql.py
from train_cql import add_env_args, train  # noqa: E402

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
            out.append((method, params,
                        weighted_reward(cache.metrics_or_compute(ds, method, params), weights)))
    return out


def manual_baseline(ds, weights, cache) -> dict:
    """PLAN.md G2 manual-tuning baseline: each method at its default params.

    `best_default` is a generous manual analyst (tries all three methods at
    defaults, keeps the best); `pca_default` is the typical non-expert choice.
    """
    per_method = {}
    for method in SEARCH_SPACES:
        met = cache.metrics_or_compute(ds, method, default_params(method))
        per_method[method] = weighted_reward(met, weights)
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=ALL_DATASETS,
                    help="LODO pool (each needs a precomputed grid)")
    ap.add_argument("--holdouts", nargs="+", default=None, help="default: all of --datasets")
    ap.add_argument("--cache", default="cache_store")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--train-seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--search-seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--updates", type=int, default=30000)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--eval-start", default="random",
                    help="'random' (seeded per search seed) or a method name, e.g. pca (v1)")
    ap.add_argument("--hybrid-rl-steps", type=int, default=5)
    ap.add_argument("--skip-training", action="store_true",
                    help="reuse existing checkpoints in --models")
    ap.add_argument("--models", default="models/lodo_v2")
    ap.add_argument("--out", default="experiments/lodo_results_v2.json")
    add_env_args(ap)
    ap.set_defaults(episodes=200)
    args = ap.parse_args()
    holdouts = args.holdouts or args.datasets

    cache = EmbeddingCache(args.cache)
    print("loading datasets ...", flush=True)
    datasets_by_name = {n: load_dataset(n) for n in args.datasets}

    results = {
        "protocol": {
            "version": 2, "budget": args.budget, "train_seeds": args.train_seeds,
            "search_seeds": args.search_seeds, "episodes_per_dataset": args.episodes,
            "horizon": args.horizon, "updates": args.updates, "alpha": args.alpha,
            "train_start": args.train_start, "eval_start": args.eval_start,
            "reward_norm": args.reward_norm, "step_cost": args.step_cost,
            "stay_prob": args.stay_prob, "interaction": not args.no_interaction,
            "hybrid_rl_steps": args.hybrid_rl_steps,
            "grid_size": sum(1 for m in SEARCH_SPACES for _ in neighbor_configs(m)),
            "intents": INTENT_PROFILES, "datasets": args.datasets,
        },
        "holdouts": {},
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    for holdout in holdouts:
        t0 = time.time()
        ds = datasets_by_name[holdout]
        train_sets = [d for n, d in datasets_by_name.items() if n != holdout]
        print(f"\n=== holdout: {holdout} ===", flush=True)

        # 1) policies (one per training seed, shared across intents)
        agents = []
        for seed in args.train_seeds:
            p = Path(args.models) / f"cql_no_{holdout}_s{seed}.pt"
            if args.skip_training and p.exists():
                agents.append((seed, DiscreteCQLAgent.from_checkpoint(str(p))))
            else:
                print(f"  training seed {seed} ...", flush=True)
                agents.append((seed, train(train_sets, cache, args, seed=seed, out=p)))

        # RL/hybrid starts: random -> one start per search seed (same seeds as
        # BO/random); a fixed method -> deterministic, one run per policy
        starts = ([(s, "random") for s in args.search_seeds] if args.eval_start == "random"
                  else [(None, args.eval_start)])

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

            for tseed, agent in agents:
                for sseed, start in starts:
                    rl = rl_rollout(agent, ds, weights, cache, args.budget,
                                    start=start, seed=sseed)
                    runs["rl"].append({
                        "train_seed": tseed, "search_seed": sseed,
                        "best_reward": rl["best_reward"], "best_config": rl["best_config"],
                        "n_evals": len(rl["curve"]), "committed": rl["committed"],
                        "start": list(rl["visited"][0][:2]),
                        "curve": pad(rl["curve"], args.budget),
                        **curve_stats(rl["curve"], lo, hi, args.budget)})

                    hyb = hybrid_search(agent, ds, weights, cache, args.budget,
                                        rl_steps=args.hybrid_rl_steps, start=start,
                                        seed=sseed,
                                        random_state=tseed if sseed is None else sseed)
                    runs["hybrid"].append({
                        "train_seed": tseed, "search_seed": sseed,
                        "best_reward": hyb["best_reward"], "best_config": hyb["best_config"],
                        "rl_evals": len(hyb["rl"]["curve"]),
                        "curve": pad(hyb["curve"], args.budget),
                        **curve_stats(hyb["curve"], lo, hi, args.budget)})

            holdout_res[intent_name] = {
                "grid_optimum": {"reward": hi, "config": [opt_method, opt_params]},
                "grid_min": lo,
                "manual": manual,
                "runs": runs,
            }
            auc = {k: np.mean([r["auc_norm"] for r in runs[k]]) for k in runs}
            rl_n = np.mean([r["n_evals"] for r in runs["rl"]])
            print(f"  [{intent_name:8s}] opt={hi:.4f} ({opt_method:6s}) AUC "
                  + " ".join(f"{k}={v:.3f}" for k, v in auc.items())
                  + f"  rl_evals={rl_n:.1f}", flush=True)

        results["holdouts"][holdout] = holdout_res
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1, default=str)
        print(f"  done in {time.time() - t0:.0f}s -> {out_path}", flush=True)

    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
