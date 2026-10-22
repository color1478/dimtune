"""Meta-feature ablation: do dataset meta-features actually carry the transfer?

PLAN.md §4 lists "메타피처가 전이를 담보하지 못함" as a core risk and asks for an
early ablation. Protocol: for each holdout, train two otherwise-identical CQL
policies on the remaining datasets —

  * full    : the normal state (phi(X) included)
  * no-meta : phi(X) zeroed out at both data collection and rollout

— then compare their holdout rollouts. If the no-meta policy matches the full
one, the meta-features are dead weight; if it collapses to a dataset-agnostic
"average" walk, they are doing their job.

The policy is goal-conditioned on w, so one trained policy can be rolled out
under every intent profile for free — training dominates the cost, so we pay it
once per (holdout, variant, seed) and harvest 4 paired comparisons from it.

Usage:
    python scripts/ablate_metafeatures.py                     # all 9 holdouts
    python scripts/ablate_metafeatures.py --holdouts wine har
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import dimtune.rl.env as rl_env
from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.metrics.quality import METRIC_NAMES
from dimtune.rl.agent import DiscreteCQLAgent
from dimtune.rl.env import ACTIONS, GridTuningEnv, collect_offline_transitions
from dimtune.rl.state import STATE_DIM, meta_features as real_meta_features

ALL_DATASETS = [
    "iris", "wine", "breast_cancer", "digits",
    "optdigits", "satimage", "texture", "har", "mnist",
]


class _ZeroMeta:
    """Context manager that zeroes phi(X) inside GridTuningEnv."""

    def __enter__(self):
        rl_env.meta_features = lambda X, y=None, **kw: np.zeros_like(
            real_meta_features(X, y, **kw))
        return self

    def __exit__(self, *exc):
        rl_env.meta_features = real_meta_features


def rollout(ds, weights, cache, agent, budget):
    env = GridTuningEnv(ds, weights, cache, horizon=budget)
    s = env.reset()
    curve = [float(env.best_R)]
    done = False
    while not done:
        s, _, done, info = env.step(agent.act(s, env.action_mask()))
        curve.append(float(info["best_R"]))
    return curve[:budget]


def steps_to(curve, lo, hi, q=0.95):
    thr = lo + q * (hi - lo)
    for i, v in enumerate(curve):
        if v >= thr:
            return i + 1
    return None


INTENT_PROFILES: dict[str, dict[str, float]] = {
    "uniform": {m: 0.25 for m in METRIC_NAMES},
    "cluster": {"knn_accuracy": 0.4, "trustworthiness": 0.3,
                "continuity": 0.2, "distance_correlation": 0.1},
    "local":   {"trustworthiness": 0.4, "continuity": 0.4,
                "knn_accuracy": 0.1, "distance_correlation": 0.1},
    "global":  {"distance_correlation": 0.5, "continuity": 0.2,
                "trustworthiness": 0.2, "knn_accuracy": 0.1},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdouts", nargs="+", default=ALL_DATASETS)
    ap.add_argument("--cache", default="cache_store")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--updates", type=int, default=30000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--out", default="experiments/metafeature_ablation.json")
    args = ap.parse_args()

    from dimtune.dr.methods import SEARCH_SPACES, neighbor_configs
    from dimtune.metrics import weighted_reward

    cache = EmbeddingCache(args.cache)
    datasets = {n: load_dataset(n) for n in ALL_DATASETS}

    results = {"protocol": {**vars(args), "intents": INTENT_PROFILES},
               "holdouts": {}}
    for holdout in args.holdouts:
        ds = datasets[holdout]
        train_sets = [d for n, d in datasets.items() if n != holdout]
        print(f"\n=== holdout: {holdout} ===", flush=True)

        # grid min-max per intent, for normalization
        span = {}
        for intent, w in INTENT_PROFILES.items():
            rewards = [weighted_reward(cache.get_or_compute(ds, m, p)["metrics"], w)
                       for m in SEARCH_SPACES for p in neighbor_configs(m)]
            span[intent] = (float(min(rewards)), float(max(rewards)))

        row: dict = {}
        for variant in ("full", "no_meta"):
            row[variant] = {}
            for seed in args.seeds:
                t0 = time.time()
                ctx = _ZeroMeta() if variant == "no_meta" else None
                if ctx:
                    ctx.__enter__()
                try:
                    tr = collect_offline_transitions(
                        train_sets, cache, n_episodes_per_dataset=args.episodes,
                        horizon=10, random_state=seed)
                    agent = DiscreteCQLAgent(STATE_DIM, ACTIONS, seed=seed)
                    agent.train_offline(tr, n_updates=args.updates, seed=seed)
                    # one training, every intent rolled out (goal-conditioned policy)
                    curves = {intent: rollout(ds, w, cache, agent, args.budget)
                              for intent, w in INTENT_PROFILES.items()}
                finally:
                    if ctx:
                        ctx.__exit__()

                per_intent = {}
                for intent, curve in curves.items():
                    lo, hi = span[intent]
                    sp = max(hi - lo, 1e-12)
                    nrm = [(min(v, hi) - lo) / sp for v in curve]
                    per_intent[intent] = {
                        "curve": curve,
                        "best": curve[-1],
                        "norm_at_3": nrm[2],
                        "final_norm": nrm[-1],
                        "auc_norm": float(np.mean(nrm)),
                        "steps_to_95": steps_to(curve, lo, hi),
                    }
                row[variant][str(seed)] = per_intent
                print(f"  {variant:8s} seed{seed} " + "  ".join(
                    f"{i[:5]}:auc={per_intent[i]['auc_norm']:.3f}"
                    for i in INTENT_PROFILES) + f"  ({time.time() - t0:.0f}s)",
                    flush=True)
        results["holdouts"][holdout] = row

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=1, default=str)

    # ---- paired summary over all (holdout, intent, seed) cells ----
    deltas = {"auc_norm": [], "norm_at_3": [], "final_norm": []}
    for holdout, row in results["holdouts"].items():
        for seed in map(str, args.seeds):
            for intent in INTENT_PROFILES:
                f_ = row["full"][seed][intent]
                n_ = row["no_meta"][seed][intent]
                for k in deltas:
                    deltas[k].append(f_[k] - n_[k])
    print("\n=== full - no_meta (positive = meta-features help) ===")
    for k, vals in deltas.items():
        vals = np.array(vals)
        print(f"  {k:10s} mean {vals.mean():+.4f}  median {np.median(vals):+.4f}  "
              f"full wins {int((vals > 1e-9).sum())}/{len(vals)}  "
              f"ties {int((np.abs(vals) <= 1e-9).sum())}")
    results["summary"] = {k: {"mean": float(np.mean(v)),
                              "median": float(np.median(v)),
                              "full_wins": int(np.sum(np.array(v) > 1e-9)),
                              "ties": int(np.sum(np.abs(np.array(v)) <= 1e-9)),
                              "n": len(v)} for k, v in deltas.items()}
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=1, default=str)
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
