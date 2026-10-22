"""Download the OpenML catalog (cached locally) and print a summary table.

Usage:
    python scripts/fetch_datasets.py                 # all 18 datasets
    python scripts/fetch_datasets.py --names har usps isolet
    python scripts/fetch_datasets.py --max-samples 3000
"""
from __future__ import annotations

import argparse
import time

from dimtune.data import OPENML_CATALOG, load_openml


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--names", nargs="+", default=list(OPENML_CATALOG))
    ap.add_argument("--max-samples", type=int, default=5000)
    args = ap.parse_args()

    print(f"{'dataset':16s} {'domain':10s} {'n':>6s} {'d':>6s} {'classes':>8s} {'sec':>6s}")
    print("-" * 60)
    ok, failed = 0, []
    for name in args.names:
        t0 = time.time()
        try:
            ds = load_openml(name, max_samples=args.max_samples)
            n_classes = len(set(ds.y.tolist())) if ds.y is not None else 0
            print(f"{name:16s} {ds.meta['domain']:10s} {ds.n:6d} {ds.d:6d} "
                  f"{n_classes:8d} {time.time() - t0:6.1f}")
            ok += 1
        except Exception as e:
            failed.append(name)
            print(f"{name:16s} FAILED: {e}")
    print("-" * 60)
    print(f"{ok}/{len(args.names)} loaded" + (f", failed: {failed}" if failed else ""))


if __name__ == "__main__":
    main()
