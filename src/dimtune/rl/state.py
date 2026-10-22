"""State representation: dataset meta-features + intent + current config.

s_t = [ phi(X)  ||  intent weights w  ||  config encoding  ||  R_t  ||  budget ]

Meta-features are what make the policy *transferable* across datasets
(docs/DESIGN.md §5.1).
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew

from ..dr.methods import DR_METHODS, SEARCH_SPACES
from ..metrics.quality import METRIC_NAMES


def meta_features(X: np.ndarray, y: np.ndarray | None = None, sample: int = 1000,
                  random_state: int = 42) -> np.ndarray:
    """~11-dim dataset descriptor phi(X). Cheap to compute, scale-aware."""
    n, d = X.shape
    rng = np.random.default_rng(random_state)
    idx = rng.choice(n, size=min(sample, n), replace=False)
    Xs = X[idx]

    # intrinsic dimension estimate: #PCs for 90% variance (on the subsample)
    from sklearn.decomposition import PCA

    p = PCA(n_components=min(Xs.shape[0], Xs.shape[1], 50)).fit(Xs)
    cum = np.cumsum(p.explained_variance_ratio_)
    intrinsic = int(np.searchsorted(cum, 0.9) + 1)

    # pairwise-distance distribution statistics
    m = min(500, Xs.shape[0])
    D = np.linalg.norm(Xs[:m, None, :] - Xs[None, :m, :], axis=-1)
    tri = D[np.triu_indices(m, k=1)]
    tri_mean = tri.mean() if tri.size else 0.0

    n_classes = len(np.unique(y)) if y is not None else 0
    sparsity = float(np.mean(np.abs(X) < 1e-8))

    return np.array(
        [
            np.log10(n),
            np.log10(d),
            np.log10(intrinsic + 1),
            intrinsic / d,
            n_classes / 50.0,
            sparsity,
            float(tri.std() / (tri_mean + 1e-9)),   # distance CV
            float(skew(tri)) if tri.size > 2 else 0.0,
            float(kurtosis(tri)) if tri.size > 3 else 0.0,
            float(np.median(tri) / (tri_mean + 1e-9)),
            d / n,
        ],
        dtype=np.float32,
    )


def encode_config(method: str, params: dict) -> np.ndarray:
    """One-hot method + normalized grid position for each parameter axis."""
    method_oh = np.zeros(len(DR_METHODS), dtype=np.float32)
    method_oh[DR_METHODS.index(method)] = 1.0

    # fixed-width parameter slots: 2 axes max per method (grid position in [0,1])
    slots = np.zeros(2, dtype=np.float32)
    space = SEARCH_SPACES[method]
    for ax, (pname, values) in enumerate(space.items()):
        if ax >= 2:
            break
        if pname in params:
            slots[ax] = values.index(params[pname]) / max(1, len(values) - 1)
    return np.concatenate([method_oh, slots])


def build_state(
    phi: np.ndarray,
    weights: dict[str, float],
    method: str,
    params: dict,
    current_reward: float,
    step_frac: float,
) -> np.ndarray:
    w = np.array([weights.get(nm, 0.0) for nm in METRIC_NAMES], dtype=np.float32)
    cfg = encode_config(method, params)
    tail = np.array([current_reward, step_frac], dtype=np.float32)
    return np.concatenate([phi, w, cfg, tail])


STATE_DIM = 11 + len(METRIC_NAMES) + len(DR_METHODS) + 2 + 2
