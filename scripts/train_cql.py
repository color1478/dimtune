"""Train the CQL policy from cached transitions (offline).

Usage:
    python scripts/train_cql.py --datasets digits wine --updates 5000
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.rl.agent import DiscreteCQLAgent
from dimtune.rl.env import ACTIONS, collect_offline_transitions
from dimtune.rl.state import STATE_DIM


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["digits", "wine", "breast_cancer"])
    ap.add_argument("--cache", default="cache_store")
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--horizon", type=int, default=10)
    ap.add_argument("--updates", type=int, default=5000)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--out", default="models/cql_policy.pt")
    args = ap.parse_args()

    cache = EmbeddingCache(args.cache)
    datasets = [load_dataset(n) for n in args.datasets]

    print("collecting offline transitions from the cached grid ...")
    transitions = collect_offline_transitions(
        datasets, cache, n_episodes_per_dataset=args.episodes, horizon=args.horizon
    )
    print(f"  {len(transitions)} transitions")

    agent = DiscreteCQLAgent(STATE_DIM, ACTIONS, alpha=args.alpha)
    logs = agent.train_offline(transitions, n_updates=args.updates)
    for row in logs:
        print(row)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    agent.save(args.out)
    print(f"saved policy -> {args.out}")


if __name__ == "__main__":
    main()
