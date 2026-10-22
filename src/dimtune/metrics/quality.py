"""Projection quality metrics and the intent-weighted reward.

All metrics are oriented so that **higher is better** and live in [0, 1].

    m(X, Y) = [trustworthiness, continuity, knn_accuracy, distance_correlation]

The intent-weighted reward (docs/DESIGN.md §3):

    R(X, Y; w) = sum_i  w_i * m_i(X, Y),   sum(w) = 1, w >= 0
"""
from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.manifold import trustworthiness as _sk_trustworthiness
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

METRIC_NAMES = ["trustworthiness", "continuity", "knn_accuracy", "distance_correlation"]

DEFAULT_K = 10


def trustworthiness(X: np.ndarray, Y: np.ndarray, k: int = DEFAULT_K) -> float:
    """Penalizes *false neighbors*: points close in Y but not in X."""
    k = min(k, (X.shape[0] - 1) // 2)
    return float(_sk_trustworthiness(X, Y, n_neighbors=k))


def continuity(X: np.ndarray, Y: np.ndarray, k: int = DEFAULT_K) -> float:
    """Penalizes *missing neighbors*: points close in X but not in Y.

    Continuity is the dual of trustworthiness — swap the roles of the two
    spaces (Venna & Kaski, 2001). We therefore reuse the sklearn
    implementation with X and Y exchanged.
    """
    k = min(k, (X.shape[0] - 1) // 2)
    return float(_sk_trustworthiness(Y, X, n_neighbors=k))


def knn_accuracy(
    Y: np.ndarray, y: Optional[np.ndarray], k: int = DEFAULT_K, cv: int = 3
) -> Optional[float]:
    """kNN classification accuracy in the embedding (needs labels)."""
    if y is None:
        return None
    k = min(k, Y.shape[0] - 1)
    clf = KNeighborsClassifier(n_neighbors=k)
    return float(np.mean(cross_val_score(clf, Y, y, cv=cv)))


def distance_correlation(
    X: np.ndarray, Y: np.ndarray, max_pairs: int = 100_000, random_state: int = 42
) -> float:
    """Spearman rank correlation between pairwise distances (global structure).

    Subsamples pairs for large n; mapped from [-1, 1] to [0, 1].
    """
    n = X.shape[0]
    n_pairs = n * (n - 1) // 2
    if n_pairs > max_pairs:
        rng = np.random.default_rng(random_state)
        i = rng.integers(0, n, size=max_pairs)
        j = rng.integers(0, n, size=max_pairs)
        mask = i != j
        i, j = i[mask], j[mask]
        dx = np.linalg.norm(X[i] - X[j], axis=1)
        dy = np.linalg.norm(Y[i] - Y[j], axis=1)
    else:
        dx = pdist(X)
        dy = pdist(Y)
    rho = spearmanr(dx, dy).statistic
    return float((rho + 1.0) / 2.0)


def compute_metrics(
    X: np.ndarray,
    Y: np.ndarray,
    y: Optional[np.ndarray] = None,
    k: int = DEFAULT_K,
) -> dict[str, Optional[float]]:
    """Compute the full metric vector m(X, Y)."""
    return {
        "trustworthiness": trustworthiness(X, Y, k=k),
        "continuity": continuity(X, Y, k=k),
        "knn_accuracy": knn_accuracy(Y, y, k=k),
        "distance_correlation": distance_correlation(X, Y),
    }


def weighted_reward(metrics: dict[str, Optional[float]], weights: dict[str, float]) -> float:
    """R = sum_i w_i * m_i, renormalizing over metrics that are available.

    (e.g. knn_accuracy is None for unlabeled data — its weight is
    redistributed proportionally over the remaining metrics.)
    """
    avail = {name: v for name, v in metrics.items() if v is not None}
    w = {name: max(0.0, float(weights.get(name, 0.0))) for name in avail}
    total = sum(w.values())
    if total <= 0:
        w = {name: 1.0 for name in avail}
        total = len(avail)
    return sum(avail[name] * w[name] / total for name in avail)
