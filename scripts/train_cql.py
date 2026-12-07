"""Train the CQL policy from cached transitions (offline).

Usage:
    python scripts/train_cql.py --datasets digits wine --updates 5000

Every v2 env setting (docs/DESIGN.md §9-10) is a flag so each fix can be
ablated on its own; the settings are stored in the checkpoint.
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.rl.agent import DiscreteCQLAgent
from dimtune.rl.env import ACTIONS, REWARD_NORMS, collect_offline_transitions
from dimtune.rl.state import state_dim


def add_env_args(ap: argparse.ArgumentParser) -> None:
    """Training-env flags shared by train_cql / evaluate_lodo / ablations."""
    ap.add_argument("--episodes", type=int, default=30, help="episodes per dataset")
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--train-start", default="random",
                    help="episode start for data collection: 'random' (v2) or a method (v1: pca)")
    ap.add_argument("--reward-norm", default="grid", choices=REWARD_NORMS,
                    help="grid: per-dataset grid min-max of the weighted score (v2); "
                         "metric: per-metric min-max first (ablation); none: raw (v1)")
    ap.add_argument("--step-cost", type=float, default=0.01,
                    help="cost per evaluation in normalized-score units")
    ap.add_argument("--stay-prob", type=float, default=0.1,
                    help="behaviour policy's COMMIT probability per step")
    ap.add_argument("--no-interaction", action="store_true",
                    help="drop the w (x) phi block from the state (ablation)")


def env_kwargs(args, zero_meta: bool = False) -> dict:
    return dict(horizon=args.horizon, start=args.train_start,
                reward_norm=args.reward_norm, step_cost=args.step_cost,
                stay_prob=args.stay_prob, interaction=not args.no_interaction,
                zero_meta=zero_meta)


def train(datasets, cache, args, seed: int = 42, zero_meta: bool = False,
          out: str | Path | None = None) -> DiscreteCQLAgent:
    kw = env_kwargs(args, zero_meta)
    transitions = collect_offline_transitions(
        datasets, cache, n_episodes_per_dataset=args.episodes, random_state=seed, **kw)
    agent = DiscreteCQLAgent(state_dim(kw["interaction"]), ACTIONS, alpha=args.alpha, seed=seed)
    logs = agent.train_offline(transitions, n_updates=args.updates, seed=seed)
    agent.meta = {**kw, "alpha": args.alpha, "updates": args.updates, "seed": seed,
                  "episodes": args.episodes, "n_transitions": len(transitions),
                  "datasets": [d.name for d in datasets], "logs": logs[-3:]}
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        agent.save(str(out), meta=agent.meta)
    return agent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["digits", "wine", "breast_cancer"])
    ap.add_argument("--cache", default="cache_store")
    ap.add_argument("--updates", type=int, default=5000)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="models/cql_policy.pt")
    add_env_args(ap)
    args = ap.parse_args()

    cache = EmbeddingCache(args.cache)
    datasets = [load_dataset(n) for n in args.datasets]

    print("collecting offline transitions from the cached grid + training ...", flush=True)
    agent = train(datasets, cache, args, seed=args.seed, out=args.out)
    print(f"  {agent.meta['n_transitions']} transitions")
    for row in agent.meta["logs"]:
        print(row)
    print(f"saved policy -> {args.out}")


if __name__ == "__main__":
    main()
