"""Leave-one-dataset-out transfer evaluation: CQL policy vs BO vs random.

For the held-out dataset, every searcher gets the same budget B of metric
evaluations; we record the **best-so-far curve** for each, not just the final
number — sample efficiency is the claim, and only the curve shows it. The
curves feed the "탐색 효율" panel of `scripts/visualize.py`.

Usage:
    python scripts/evaluate_transfer.py --holdout wine --budget 20
    python scripts/visualize.py --dataset wine --transfer transfer_wine.json
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from dimtune.baselines import bo_search, random_search
from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.metrics.quality import METRIC_NAMES
from dimtune.rl.agent import DiscreteCQLAgent
from dimtune.rl.env import ACTIONS, GridTuningEnv
from dimtune.rl.state import STATE_DIM


def _running_max(values: list[float]) -> list[float]:
    return [float(v) for v in np.maximum.accumulate(values)]


def rl_search(ds, weights, cache, policy_path: str, budget: int) -> dict:
    agent = DiscreteCQLAgent(STATE_DIM, ACTIONS)
    agent.load(policy_path)
    env = GridTuningEnv(ds, weights, cache, horizon=budget)
    s = env.reset()
    curve = [float(env.best_R)]          # the reset evaluation is step 1 of the budget
    done = False
    while not done:
        s, _, done, info = env.step(agent.act(s, env.action_mask()))
        curve.append(float(info["best_R"]))
    return {
        "best_reward": info["best_R"],
        "best_config": info["best"],
        "curve": curve[:budget],
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--holdout", default="wine")
    ap.add_argument("--cache", default="cache_store")
    ap.add_argument("--policy", default="models/cql_policy.pt")
    ap.add_argument("--budget", type=int, default=20)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    cache = EmbeddingCache(args.cache)
    ds = load_dataset(args.holdout)
    weights = {name: 1.0 / len(METRIC_NAMES) for name in METRIC_NAMES}

    results = {"holdout": args.holdout, "budget": args.budget, "runs": []}
    for seed in args.seeds:
        rnd = random_search(ds, weights, cache, budget=args.budget, random_state=seed)
        bo = bo_search(ds, weights, cache, budget=args.budget, random_state=seed)
        rl = rl_search(ds, weights, cache, args.policy, budget=args.budget)

        # keep the curves, drop the verbose per-trial history
        rnd["curve"] = [h["best"] for h in rnd.pop("history")]
        bo["curve"] = _running_max([h["reward"] for h in bo.pop("history")])

        run = {"seed": seed, "random": rnd, "bo": bo, "rl": rl}
        results["runs"].append(run)
        print(json.dumps({k: (v if k == "seed" else {"best_reward": v["best_reward"],
                                                     "best_config": v["best_config"]})
                          for k, v in run.items()}, indent=2, default=str))

    out = args.out or f"transfer_{args.holdout}.json"
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nwrote {out} (curves included — feed it to scripts/visualize.py --transfer)")


if __name__ == "__main__":
    main()
