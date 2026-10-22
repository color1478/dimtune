"""Build the interactive HTML result report.

The report answers three things in one page: which method won and why (모델
비교), what the data itself looks like (데이터 분석), and what each visible blob
actually is (군집 설명). White surface, single self-contained file, no CDN.

Usage:
    # sklearn built-in or OpenML catalog name
    python scripts/visualize.py --dataset wine --intent "군집이 잘 보이게 해줘"

    # your own CSV (column names become the feature names in cluster cards)
    python scripts/visualize.py --csv mydata.csv --label-column target

    # let the trained CQL policy pick the recommendation, and fold in the
    # transfer experiment as a search-efficiency panel
    python scripts/visualize.py --dataset wine --policy models/cql_policy.pt \
        --transfer transfer_wine.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dimtune.cache import EmbeddingCache
from dimtune.data import Dataset, load_dataset, preprocess
from dimtune.intent import RuleBasedExtractor, normalize_weights
from dimtune.viz import build_payload, curves_from_transfer, select_candidates, write_report


def load_csv(path: str, label_column: str = "") -> Dataset:
    import pandas as pd

    df = pd.read_csv(path)
    y = df.pop(label_column).to_numpy() if label_column and label_column in df.columns else None
    num = df.select_dtypes(include=[np.number])
    X, y = preprocess(num.to_numpy(), y)
    return Dataset(
        name=Path(path).stem,
        X=X, y=y,
        meta={"source": "csv", "feature_names": list(num.columns)},
    )


def rl_recommendation(ds: Dataset, weights: dict, cache: EmbeddingCache,
                      policy_path: str, steps: int):
    """Run the trained policy for `steps` and return its best config."""
    from dimtune.rl.agent import DiscreteCQLAgent
    from dimtune.rl.env import ACTIONS, GridTuningEnv
    from dimtune.rl.state import STATE_DIM

    agent = DiscreteCQLAgent(STATE_DIM, ACTIONS)
    agent.load(policy_path)
    env = GridTuningEnv(ds, weights, cache, horizon=steps)
    s = env.reset()
    done = False
    info = {}
    while not done:
        s, _, done, info = env.step(agent.act(s))
    method, params = info["best"]
    return method, dict(params)


def main() -> None:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--dataset", help="sklearn built-in or OpenML catalog name")
    src.add_argument("--csv", help="path to a CSV file")
    ap.add_argument("--label-column", default="", help="CSV column holding the labels")
    ap.add_argument("--intent", default="", help="natural-language intent")
    ap.add_argument("--cache", default="cache_store")
    ap.add_argument("--out", default="", help="output html (default: report_<dataset>.html)")
    ap.add_argument("--methods", nargs="+", default=None)
    ap.add_argument("--per-method", type=int, default=4,
                    help="how many grid configs to compare per method")
    ap.add_argument("--policy", default="", help="CQL checkpoint; if given, it picks the winner")
    ap.add_argument("--steps", type=int, default=8, help="policy horizon")
    ap.add_argument("--transfer", default="", help="transfer_<ds>.json -> search-efficiency panel")
    ap.add_argument("--max-points", type=int, default=4000)
    args = ap.parse_args()

    ds = load_csv(args.csv, args.label_column) if args.csv else load_dataset(args.dataset)
    weights = RuleBasedExtractor().extract(args.intent) if args.intent else normalize_weights({})
    cache = EmbeddingCache(args.cache)

    print(f"dataset : {ds}")
    print(f"weights : " + ", ".join(f"{k}={v:.2f}" for k, v in weights.items()))

    recommended, selected_by = None, "grid_argmax"
    if args.policy:
        recommended = rl_recommendation(ds, weights, cache, args.policy, args.steps)
        selected_by = "cql_policy"
        print(f"policy  : {recommended[0]} {recommended[1]}")

    curves = None
    if args.transfer:
        curves = curves_from_transfer(json.loads(Path(args.transfer).read_text(encoding="utf-8")))
        if curves is None:
            print(f"[warn] {args.transfer} has no per-step curves — "
                  f"re-run scripts/evaluate_transfer.py to record them")

    def progress(i, n, method, params):
        print(f"  [{i:>2}/{n}] {method:5s} {params}")

    payload = build_payload(
        ds, weights, cache,
        intent_text=args.intent,
        candidates=select_candidates(args.methods, args.per_method),
        recommended=recommended,
        selected_by=selected_by,
        curves=curves,
        max_points=args.max_points,
        on_progress=progress,
    )

    out = Path(args.out) if args.out else Path(f"report_{ds.name}.html")
    write_report(out, payload)
    size_kb = out.stat().st_size / 1024
    b = payload["best"]
    print(f"\nbest    : {b['method']} {b['params']}  R={b['reward']:.4f}")
    print(f"clusters: k={payload['clusters_quality']['k']}, "
          f"silhouette={payload['clusters_quality']['silhouette']:.3f}, "
          f"mean neighborhood preservation={payload['clusters_quality']['mean_reliability']:.3f}")
    print(f"report  : {out}  ({size_kb:.0f} KB)")


if __name__ == "__main__":
    main()
