"""Precompute the (dataset x method x params) grid into the cache.

Usage:
    python scripts/precompute.py --datasets digits wine breast_cancer --cache cache_store
"""
from __future__ import annotations

import argparse
import time

from dimtune.cache import EmbeddingCache
from dimtune.data import load_dataset
from dimtune.dr.methods import SEARCH_SPACES, neighbor_configs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=["digits", "wine", "breast_cancer"])
    ap.add_argument("--cache", default="cache_store")
    ap.add_argument("--methods", nargs="+", default=list(SEARCH_SPACES))
    args = ap.parse_args()

    cache = EmbeddingCache(args.cache)
    for name in args.datasets:
        ds = load_dataset(name)
        for method in args.methods:
            for params in neighbor_configs(method):
                t0 = time.time()
                rec = cache.get_or_compute(ds, method, params)
                status = "hit " if time.time() - t0 < 0.05 else "calc"
                print(f"[{status}] {name:15s} {method:5s} {params} "
                      f"-> {rec['metrics']}")


if __name__ == "__main__":
    main()
