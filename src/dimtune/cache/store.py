"""Disk-backed cache of (dataset, method, params) -> embedding + metrics.

Key design (docs/DESIGN.md §4): the cache doubles as the *offline RL
dataset* — RL training only needs the metric vectors, never the embeddings,
so training is lightweight once the grid is precomputed.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

from ..data import Dataset
from ..dr import run_dr
from ..metrics import compute_metrics

CACHE_VERSION = 1


def canonical_key(dataset_id: str, method: str, params: dict[str, Any]) -> str:
    blob = json.dumps({"d": dataset_id, "m": method, "p": params}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:20]


class EmbeddingCache:
    def __init__(self, root: str | Path = "cache_store"):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def _paths(self, key: str) -> tuple[Path, Path]:
        return self.root / f"{key}.npz", self.root / f"{key}.json"

    def get(self, dataset_id: str, method: str, params: dict[str, Any]) -> Optional[dict]:
        key = canonical_key(dataset_id, method, params)
        npz_path, meta_path = self._paths(key)
        if not (npz_path.exists() and meta_path.exists()):
            return None
        record = json.loads(meta_path.read_text())
        record["embedding"] = np.load(npz_path)["Y"]
        return record

    def put(
        self,
        dataset_id: str,
        method: str,
        params: dict[str, Any],
        Y: np.ndarray,
        metrics: dict[str, Optional[float]],
        elapsed_sec: float,
    ) -> None:
        key = canonical_key(dataset_id, method, params)
        npz_path, meta_path = self._paths(key)
        np.savez_compressed(npz_path, Y=Y.astype(np.float32))
        meta_path.write_text(
            json.dumps(
                {
                    "version": CACHE_VERSION,
                    "dataset_id": dataset_id,
                    "method": method,
                    "params": params,
                    "metrics": metrics,
                    "elapsed_sec": elapsed_sec,
                },
                indent=2,
            )
        )

    def get_metrics(self, dataset_id: str, method: str, params: dict[str, Any]) -> Optional[dict]:
        """Metric vector only (no npz load) — the hot path of offline RL, which
        never needs embeddings. None on a miss."""
        key = canonical_key(dataset_id, method, params)
        npz_path, meta_path = self._paths(key)
        if not (npz_path.exists() and meta_path.exists()):
            return None
        return json.loads(meta_path.read_text())["metrics"]

    def metrics_or_compute(self, dataset: Dataset, method: str, params: dict[str, Any]) -> dict:
        hit = self.get_metrics(dataset.name, method, params)
        return hit if hit is not None else self.get_or_compute(dataset, method, params)["metrics"]

    def get_or_compute(
        self, dataset: Dataset, method: str, params: dict[str, Any], random_state: int = 42
    ) -> dict:
        """Cache hit -> instant; miss -> compute DR + metrics, then store."""
        hit = self.get(dataset.name, method, params)
        if hit is not None:
            return hit
        t0 = time.time()
        Y = run_dr(dataset.X, method, params, random_state=random_state)
        metrics = compute_metrics(dataset.X, Y, dataset.y)
        elapsed = time.time() - t0
        self.put(dataset.name, method, params, Y, metrics, elapsed)
        record = {
            "version": CACHE_VERSION,
            "dataset_id": dataset.name,
            "method": method,
            "params": params,
            "metrics": metrics,
            "elapsed_sec": elapsed,
            "embedding": Y,
        }
        return record

    def all_records(self, dataset_id: Optional[str] = None) -> list[dict]:
        """Metric-only records (no embeddings) — the offline RL dataset."""
        out = []
        for meta_path in sorted(self.root.glob("*.json")):
            record = json.loads(meta_path.read_text())
            if dataset_id is None or record["dataset_id"] == dataset_id:
                out.append(record)
        return out
