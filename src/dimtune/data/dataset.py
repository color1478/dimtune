"""Dataset container, loaders, and preprocessing pipeline.

Design (docs/DESIGN.md §1):
    raw -> impute(median) -> standardize -> stratified subsample (cap 5000)
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn import datasets as skds
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

MAX_SAMPLES_DEFAULT = 5000


@dataclass
class Dataset:
    """Uniform container for a (preprocessed) high-dimensional dataset."""

    name: str
    X: np.ndarray                      # (n, d) float32, standardized
    y: Optional[np.ndarray] = None     # (n,) labels if available
    meta: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return self.X.shape[0]

    @property
    def d(self) -> int:
        return self.X.shape[1]

    def __repr__(self) -> str:  # pragma: no cover
        return f"Dataset({self.name}, n={self.n}, d={self.d})"


def preprocess(
    X: np.ndarray,
    y: Optional[np.ndarray] = None,
    max_samples: int = MAX_SAMPLES_DEFAULT,
    random_state: int = 42,
) -> tuple[np.ndarray, Optional[np.ndarray]]:
    """Impute -> standardize -> (stratified) subsample."""
    X = np.asarray(X, dtype=np.float64)
    X = SimpleImputer(strategy="median").fit_transform(X)
    X = StandardScaler().fit_transform(X)

    n = X.shape[0]
    if n > max_samples:
        rng = np.random.default_rng(random_state)
        if y is not None:
            # stratified subsample: proportional per class
            idx_parts = []
            classes, counts = np.unique(y, return_counts=True)
            for c, cnt in zip(classes, counts):
                take = max(1, int(round(cnt / n * max_samples)))
                cls_idx = np.flatnonzero(y == c)
                idx_parts.append(rng.choice(cls_idx, size=min(take, cnt), replace=False))
            idx = np.concatenate(idx_parts)
        else:
            idx = rng.choice(n, size=max_samples, replace=False)
        X = X[idx]
        y = y[idx] if y is not None else None
    return X.astype(np.float32), y


_BUILTIN = {
    "digits": skds.load_digits,
    "wine": skds.load_wine,
    "breast_cancer": skds.load_breast_cancer,
    "iris": skds.load_iris,
}


def load_builtin(name: str, max_samples: int = MAX_SAMPLES_DEFAULT) -> Dataset:
    """Load a sklearn built-in dataset through the standard pipeline.

    Feature names ride along in `meta` — the report's cluster cards name the
    variables that drive each blob, which is the whole point of the panel.
    """
    if name not in _BUILTIN:
        raise KeyError(f"unknown builtin dataset {name!r}; available: {list(_BUILTIN)}")
    bunch = _BUILTIN[name]()
    X, y = preprocess(bunch.data, bunch.target, max_samples=max_samples)
    meta = {"source": "sklearn"}
    # sklearn hands these back as a list for some datasets and an ndarray for
    # others — `or []` on an ndarray raises, so test for None explicitly.
    raw_names = getattr(bunch, "feature_names", None)
    names = [str(v) for v in raw_names] if raw_names is not None else []
    if len(names) == X.shape[1]:
        meta["feature_names"] = names
    return Dataset(name=name, X=X, y=y, meta=meta)
