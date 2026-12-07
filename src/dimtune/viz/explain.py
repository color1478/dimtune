"""Turn a 2-D embedding into *explainable* data.

A scatter plot alone answers "are there clusters?" but not the two questions a
non-expert actually has:

    1. "What *is* that blob?"            -> `explain_clusters`
       Per visual cluster: size, which original features drive it (signed
       effect size vs the global mean), and - when labels exist - which class
       dominates it and how pure it is.

    2. "Can I trust what I'm looking at?" -> `neighborhood_preservation`
       Per *point*: the fraction of its k nearest neighbours in the original
       space that survived the projection. Low values mark regions where the
       picture lies, which is exactly where a naive reader over-interprets.

    3. "Which points actually *are* this cluster?" -> `core_score`
       Per *point*, measured in the ORIGINAL space: how much closer it sits to
       its own cluster's centre than to the nearest rival centre. A point can
       land deep inside a blob on screen and still be peripheral in the real
       data — that gap is invisible on an ordinary scatter plot, and it is what
       the core/edge view encodes as size and opacity.

Everything here operates on the preprocessed X (docs/DESIGN.md S1 -> imputed,
standardized), so a cluster mean is already an effect size in standard
deviations.
"""
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

#: Cap on visual clusters - matches the 8-slot categorical palette. Past this
#: many colours, identity stops being readable (and the palette must not cycle).
MAX_CLUSTERS = 8

DEFAULT_K = 10


# ---------------------------------------------------------------------------
# Clustering the *picture* (not the raw data)
# ---------------------------------------------------------------------------
def find_clusters(
    Y: np.ndarray,
    y: Optional[np.ndarray] = None,
    k: Optional[int] = None,
    random_state: int = 42,
) -> tuple[np.ndarray, int]:
    """K-means on the 2-D embedding: the blobs the user actually sees.

    We deliberately cluster Y and not X. The report's job is to explain the
    picture in front of the user; cross-tabulating those visual clusters
    against the true labels (see `explain_clusters`) is what reveals whether
    the picture is faithful.

    `k` defaults to the number of classes (capped at MAX_CLUSTERS) when labels
    exist, otherwise to the best silhouette over 2..MAX_CLUSTERS.

    Cluster ids are renumbered by descending size, so slot 1 is always the
    biggest blob and the colour assignment is stable across re-runs.
    """
    from sklearn.cluster import KMeans

    n = Y.shape[0]
    if k is None:
        if y is not None:
            k = int(min(len(np.unique(y)), MAX_CLUSTERS))
        else:
            k = _best_k_by_silhouette(Y, random_state=random_state)
    k = int(np.clip(k, 1, min(MAX_CLUSTERS, max(1, n - 1))))

    if k == 1:
        return np.zeros(n, dtype=int), 1

    raw = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(Y)
    order = np.argsort(-np.bincount(raw, minlength=k))   # biggest cluster first
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    return remap[raw], k


def _best_k_by_silhouette(Y: np.ndarray, random_state: int = 42) -> int:
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score

    n = Y.shape[0]
    best_k, best_s = 2, -np.inf
    for k in range(2, min(MAX_CLUSTERS, n - 1) + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=random_state).fit_predict(Y)
        s = silhouette_score(Y, labels, sample_size=min(n, 2000), random_state=random_state)
        if s > best_s:
            best_k, best_s = k, s
    return best_k


# ---------------------------------------------------------------------------
# Per-point trust
# ---------------------------------------------------------------------------
def neighborhood_preservation(
    X: np.ndarray, Y: np.ndarray, k: int = DEFAULT_K
) -> np.ndarray:
    """Per-point fraction of original k-NN that are still k-NN after projection.

    This is the point-wise decomposition of the same idea trustworthiness and
    continuity aggregate globally - it localizes *where* the projection is
    lying, which a single scalar cannot do.
    """
    from sklearn.neighbors import NearestNeighbors

    n = X.shape[0]
    k = int(min(k, max(1, n - 1)))
    nn_x = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(return_distance=False)
    nn_y = NearestNeighbors(n_neighbors=k + 1).fit(Y).kneighbors(return_distance=False)
    return np.array(
        [len(np.intersect1d(nn_x[i], nn_y[i], assume_unique=False)) / k for i in range(n)],
        dtype=np.float32,
    )


def core_score(X: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Per-point cluster membership strength, in the ORIGINAL space. -> [0, 1]

    Silhouette in spirit, centroids in practice::

        a = distance to my own cluster's centre
        b = distance to the nearest other centre
        s = (b - a) / max(a, b)          in [-1, 1]  ->  rescaled to [0, 1]

    1.0 sits at the centre of its own cluster; 0.5 is equidistant between two;
    below 0.5 the point is nearer some *other* cluster's centre than its own.

    Deliberately computed on X and not on the 2-D embedding: a projection can
    park a point in the middle of a blob it does not belong to, and the whole
    point of the core/edge view is to expose exactly that. Centroids (O(n*k*d))
    rather than full silhouette (O(n²·d)) keep it interactive on 5,000 points
    of 1,776 dimensions.
    """
    from scipy.spatial.distance import cdist

    n = X.shape[0]
    k = int(clusters.max()) + 1 if len(clusters) else 0
    if k < 2:
        return np.ones(n, dtype=np.float32)

    centroids = np.stack([X[clusters == c].mean(axis=0) for c in range(k)])
    d = cdist(X, centroids)                      # (n, k) — never materializes (n, k, d)
    rows = np.arange(n)
    a = d[rows, clusters]
    rival = d.copy()
    rival[rows, clusters] = np.inf
    b = rival.min(axis=1)
    denom = np.maximum(np.maximum(a, b), 1e-12)
    return (((b - a) / denom + 1.0) / 2.0).astype(np.float32)


# ---------------------------------------------------------------------------
# Cluster explanations
# ---------------------------------------------------------------------------
def explain_clusters(
    X: np.ndarray,
    Y: np.ndarray,
    y: Optional[np.ndarray] = None,
    feature_names: Optional[Sequence[str]] = None,
    clusters: Optional[np.ndarray] = None,
    k_clusters: Optional[int] = None,
    top_features: int = 6,
    k: int = DEFAULT_K,
    random_state: int = 42,
) -> dict:
    """Full explainability payload for one embedding.

    Returns a JSON-serializable dict:
        clusters   per-cluster cards (size, centroid, purity, top features)
        quality    silhouette in the embedding + ARI vs true labels
        reliability per-point neighbourhood preservation (float32 array)
    """
    from sklearn.metrics import adjusted_rand_score, silhouette_samples

    n, d = X.shape
    if clusters is None:
        clusters, k_found = find_clusters(Y, y, k=k_clusters, random_state=random_state)
    else:
        clusters = np.asarray(clusters, dtype=int)
        k_found = int(clusters.max()) + 1

    names = list(feature_names) if feature_names is not None else [f"f{j}" for j in range(d)]
    if len(names) != d:  # defensive: never let a stale name list mislabel a feature
        names = [f"f{j}" for j in range(d)]

    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd_safe = np.where(sd > 1e-9, sd, 1.0)

    reliability = neighborhood_preservation(X, Y, k=k)
    core = core_score(X, clusters)

    if k_found > 1:
        sil = silhouette_samples(Y, clusters)
        sil_global = float(np.mean(sil))
    else:
        sil = np.zeros(n, dtype=float)
        sil_global = 0.0

    cards = []
    for c in range(k_found):
        mask = clusters == c
        size = int(mask.sum())
        if size == 0:
            continue
        Xc = X[mask]

        # X is standardized globally, so this is already an effect size in SD.
        effect = (Xc.mean(axis=0) - mu) / sd_safe
        top = np.argsort(-np.abs(effect))[:top_features]

        card = {
            "id": c,
            "size": size,
            "share": size / n,
            "centroid": [float(v) for v in Y[mask].mean(axis=0)],
            "spread": float(np.linalg.norm(Y[mask] - Y[mask].mean(axis=0), axis=1).mean()),
            "silhouette": float(np.mean(sil[mask])),
            "reliability": float(np.mean(reliability[mask])),
            "core": float(np.mean(core[mask])),
            # points the picture places here but the original data does not
            "periphery_share": float(np.mean(core[mask] < 0.5)),
            "top_features": [
                {
                    "name": names[j],
                    "index": int(j),
                    "effect": float(effect[j]),
                    "cluster_mean": float(Xc[:, j].mean()),
                    "global_mean": float(mu[j]),
                }
                for j in top
            ],
        }

        if y is not None:
            vals, counts = np.unique(y[mask], return_counts=True)
            order = np.argsort(-counts)
            card["label_counts"] = [[_pylabel(vals[i]), int(counts[i])] for i in order]
            card["dominant_label"] = _pylabel(vals[order[0]])
            card["purity"] = float(counts[order[0]] / size)
        cards.append(card)

    quality = {
        "k": k_found,
        "silhouette": sil_global,
        "source": "kmeans_on_embedding",
        "mean_reliability": float(reliability.mean()),
        "low_reliability_share": float(np.mean(reliability < 0.5)),
        "mean_core": float(core.mean()),
        "periphery_share": float(np.mean(core < 0.5)),
        # the encoding range for the core/edge view: high-dimensional distances
        # concentrate, so the observed span is narrow and must be stated
        "core_range": [float(core.min()), float(core.max())],
    }
    if y is not None:
        quality["ari"] = float(adjusted_rand_score(y, clusters))

    return {
        "clusters": cards,
        "quality": quality,
        "assignment": clusters,
        "reliability": reliability,
        "core": core,
    }


def _pylabel(v) -> object:
    """numpy scalar -> plain int/str so the payload stays JSON-serializable."""
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return str(v)


# ---------------------------------------------------------------------------
# Dataset-level analysis panel
# ---------------------------------------------------------------------------
def feature_profile(
    X: np.ndarray,
    clusters: np.ndarray,
    feature_names: Optional[Sequence[str]] = None,
    top: int = 24,
    bins: int = 22,
) -> dict:
    """Per-variable distributions, split by the blobs on screen.

    `sep` ranks variables by how far apart the cluster means sit (in pooled
    standard deviations): the variables that actually separate what the user
    is looking at come first, so a 1,700-column dataset still opens on
    something worth reading. Histograms are shipped only for those `top`
    variables — one array per cluster over a shared bin edge, so the panel can
    overlay them without a second round trip.
    """
    n, d = X.shape
    names = list(feature_names) if feature_names is not None else [f"f{j}" for j in range(d)]
    if len(names) != d:
        names = [f"f{j}" for j in range(d)]

    clusters = np.asarray(clusters, dtype=int)
    ks = sorted(set(int(c) for c in clusters))
    masks = [clusters == k for k in ks]

    sd = X.std(axis=0)
    sd_safe = np.where(sd > 1e-9, sd, 1.0)
    if len(ks) > 1:
        means = np.vstack([X[m].mean(axis=0) for m in masks])     # (k, d)
        sep = (means.max(axis=0) - means.min(axis=0)) / sd_safe
    else:
        sep = np.zeros(d)

    order = np.argsort(-sep)[:min(top, d)]

    feats = []
    for j in order:
        col = X[:, j]
        lo, hi = float(col.min()), float(col.max())
        if hi - lo < 1e-9:
            hi = lo + 1.0
        edges = np.linspace(lo, hi, bins + 1)
        per_cluster = [np.histogram(col[m], bins=edges)[0].tolist() for m in masks]
        feats.append({
            "name": names[j],
            "sep": round(float(sep[j]), 3),
            "mean": round(float(col.mean()), 3),
            "std": round(float(col.std()), 3),
            "lo": round(lo, 3),
            "hi": round(hi, 3),
            "cluster_means": [round(float(col[m].mean()), 3) for m in masks],
            "hist": per_cluster,
        })
    return {"clusters": ks, "bins": bins, "features": feats}


def feature_relations(
    X: np.ndarray,
    clusters: np.ndarray,
    feature_names: Optional[Sequence[str]] = None,
    top: int = 16,
    pairs: int = 8,
) -> dict:
    """Pearson correlation among the variables that separate the blobs.

    Correlating all d columns is O(n*d^2) and unreadable past a dozen rows, so
    the matrix is restricted to the same `sep`-ranked shortlist the
    distribution panel uses. `pairs` lists the strongest off-diagonal links.
    """
    n, d = X.shape
    names = list(feature_names) if feature_names is not None else [f"f{j}" for j in range(d)]
    if len(names) != d:
        names = [f"f{j}" for j in range(d)]

    clusters = np.asarray(clusters, dtype=int)
    ks = sorted(set(int(c) for c in clusters))
    sd = X.std(axis=0)
    sd_safe = np.where(sd > 1e-9, sd, 1.0)
    if len(ks) > 1:
        means = np.vstack([X[clusters == k].mean(axis=0) for k in ks])
        sep = (means.max(axis=0) - means.min(axis=0)) / sd_safe
    else:
        sep = sd.copy()
    order = np.argsort(-sep)[:min(top, d)]

    sub = X[:, order]
    keep = sub.std(axis=0) > 1e-9          # constant columns make corrcoef nan
    order, sub = order[keep], sub[:, keep]
    if sub.shape[1] < 2:
        return {"names": [names[j] for j in order], "m": [], "pairs": []}

    m = np.corrcoef(sub, rowvar=False)
    m = np.nan_to_num(m, nan=0.0)

    best = []
    for a in range(len(order)):
        for b in range(a + 1, len(order)):
            best.append((abs(float(m[a, b])), a, b))
    best.sort(reverse=True)

    return {
        "names": [names[j] for j in order],
        "m": [[round(float(v), 3) for v in row] for row in m],
        "pairs": [{"a": names[order[a]], "b": names[order[b]], "r": round(float(m[a, b]), 3)}
                  for _, a, b in best[:pairs]],
    }


def describe_dataset(
    X: np.ndarray, y: Optional[np.ndarray] = None, name: str = "", meta: Optional[dict] = None
) -> dict:
    """Summary stats behind the report's data-profile panel."""
    n, d = X.shape
    out = {
        "name": name,
        "n": int(n),
        "d": int(d),
        "source": (meta or {}).get("source", "upload"),
        "domain": (meta or {}).get("domain"),
        # share of |z| < 1e-6 entries: how sparse/constant the raw matrix is
        "zero_share": float(np.mean(np.abs(X) < 1e-6)),
        "intrinsic_dim_95": _pca_dim_for_variance(X, 0.95),
    }
    if y is not None:
        vals, counts = np.unique(y, return_counts=True)
        order = np.argsort(-counts)
        out["n_classes"] = int(len(vals))
        out["class_counts"] = [[_pylabel(vals[i]), int(counts[i])] for i in order]
        out["imbalance"] = float(counts.max() / counts.min())
    return out


def _pca_dim_for_variance(X: np.ndarray, target: float = 0.95) -> int:
    """How many linear components 95% of the variance needs.

    A cheap read on whether the data is "really" high-dimensional - if two
    components already carry 95%, PCA is very likely the right answer and the
    whole tuning problem is easy.
    """
    from sklearn.decomposition import PCA

    n_comp = int(min(X.shape[0], X.shape[1], 256))
    if n_comp < 1:
        return 0
    ratios = PCA(n_components=n_comp).fit(X).explained_variance_ratio_
    return int(np.searchsorted(np.cumsum(ratios), target) + 1)
