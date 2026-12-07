"""State representation: dataset meta-features + intent + current config.

s_t = [ phi(X) || w || w (x) phi(X) || config encoding || R_t || best_R_t || t/T ]

Meta-features are what make the policy *transferable* across datasets
(docs/DESIGN.md §5.1). Two changes over v1, both from the M2 findings
(experiments/FINDINGS.md — the meta-feature ablation found phi(X) unused):

* phi(X) is **scaled** to O(1) by fixed transforms (`scale_meta_features`).
  v1 fed raw values — kurtosis in the hundreds next to fractions in [0, 1] —
  so a few features dominated the first layer. Fixed transforms (not z-scores
  fitted on the training datasets) because LODO trains on only 8 datasets and
  a holdout outside their range would get extreme z-scores.
* the **intent x meta-feature interaction** w (x) phi is spelled out. The policy
  has to learn "global intent AND high-dimensional data -> leave PCA"; v1 left
  that product for the MLP to discover and it learned the intent-only average
  ("global -> PCA") instead.

best_R_t is in the state because the v2 reward is the improvement of the
best-so-far score (env.py) — without it the return is not Markov in s.
"""
from __future__ import annotations

import numpy as np
from scipy.stats import kurtosis, skew

from ..dr.methods import DR_METHODS, SEARCH_SPACES
from ..metrics.quality import METRIC_NAMES

N_META = 11
N_PARAM_SLOTS = 2


def meta_features_raw(X: np.ndarray, y: np.ndarray | None = None, sample: int = 1000,
                      random_state: int = 42) -> np.ndarray:
    """11-dim dataset descriptor in natural units. Cheap to compute."""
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


def _signed_log1p(v: float) -> float:
    return float(np.sign(v) * np.log1p(abs(v)))


def scale_meta_features(raw: np.ndarray) -> np.ndarray:
    """Fixed, data-independent transforms that put every feature at O(1).

    Centres are typical values over the catalog (n <= 5000 after subsampling,
    d from 4 to ~1800); heavy-tailed moments go through a signed log.
    """
    r = np.asarray(raw, dtype=np.float64)
    out = np.array(
        [
            r[0] - 3.0,                         # log10 n:   150 -> -0.8, 5000 -> +0.7
            r[1] - 2.0,                         # log10 d:   4 -> -1.4, 784 -> +0.9
            r[2] - 1.0,                         # log10(intrinsic + 1)
            r[3] - 0.5,                         # intrinsic / d in (0, 1]
            r[4],                               # classes / 50
            r[5],                               # sparsity in [0, 1]
            r[6],                               # distance CV, ~0.1-0.6
            _signed_log1p(r[7]),                # skew
            _signed_log1p(r[8]),                # kurtosis (can reach hundreds)
            10.0 * (r[9] - 1.0),                # median / mean, ~0.9-1.05
            np.log10(r[10] + 1e-6) + 1.0,       # d / n:     iris -0.6, micro-mass +1.4
        ]
    )
    return np.clip(out, -5.0, 5.0).astype(np.float32)


def meta_features(X: np.ndarray, y: np.ndarray | None = None, sample: int = 1000,
                  random_state: int = 42) -> np.ndarray:
    """phi(X) as the policy sees it: raw descriptor -> fixed O(1) scaling."""
    return scale_meta_features(meta_features_raw(X, y, sample, random_state))


def encode_config(method: str, params: dict) -> np.ndarray:
    """One-hot method + normalized grid position for each parameter axis."""
    method_oh = np.zeros(len(DR_METHODS), dtype=np.float32)
    method_oh[DR_METHODS.index(method)] = 1.0

    # fixed-width parameter slots: 2 axes max per method (grid position in [0,1])
    slots = np.zeros(N_PARAM_SLOTS, dtype=np.float32)
    space = SEARCH_SPACES[method]
    for ax, (pname, values) in enumerate(space.items()):
        if ax >= N_PARAM_SLOTS:
            break
        if pname in params:
            slots[ax] = values.index(params[pname]) / max(1, len(values) - 1)
    return np.concatenate([method_oh, slots])


def state_dim(interaction: bool = True) -> int:
    k = len(METRIC_NAMES)
    return (N_META + k + (k * N_META if interaction else 0)
            + len(DR_METHODS) + N_PARAM_SLOTS + 3)


def build_state(
    phi: np.ndarray,
    weights: dict[str, float],
    method: str,
    params: dict,
    current_reward: float,
    step_frac: float,
    best_reward: float | None = None,
    interaction: bool = True,
) -> np.ndarray:
    w = np.array([weights.get(nm, 0.0) for nm in METRIC_NAMES], dtype=np.float32)
    parts = [np.asarray(phi, dtype=np.float32), w]
    if interaction:
        parts.append(np.outer(w, phi).ravel().astype(np.float32))
    parts.append(encode_config(method, params))
    best = current_reward if best_reward is None else best_reward
    parts.append(np.array([current_reward, best, step_frac], dtype=np.float32))
    return np.concatenate(parts)


STATE_DIM = state_dim(True)
