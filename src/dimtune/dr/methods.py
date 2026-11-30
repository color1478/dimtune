"""Unified wrappers for dimensionality reduction methods + search spaces.

The search space is a *discrete grid* on purpose: it maps 1:1 onto the
embedding cache and onto the RL action space (local moves on the grid).
See docs/DESIGN.md §2, §5.1.
"""
from __future__ import annotations

import itertools
from typing import Any, Iterator

import numpy as np

# ---------------------------------------------------------------------------
# Search spaces (discrete grids)
# ---------------------------------------------------------------------------
#: v2 grid (112 configs = 1 + 48 + 28 + 35). Two rules keep it compatible with
#: the v1 grid (46 configs) the committed experiments ran on:
#:   * every v1 value is still on its axis, so existing cache entries are reused;
#:   * the middle of every axis (= default_params, the RL start and the G2
#:     manual baseline) is unchanged: UMAP 30/0.25, t-SNE 30/12.
#: PaCMAP's middle is its library default (n_neighbors=10, MN_ratio=0.5).
#: At most two axes per method: the RL action space moves along two axes.
SEARCH_SPACES: dict[str, dict[str, list[Any]]] = {
    "pca": {},  # parameter-free baseline
    "umap": {
        "n_neighbors": [5, 10, 15, 20, 30, 50, 75, 100],
        "min_dist": [0.0, 0.05, 0.1, 0.25, 0.5, 0.8],
    },
    "tsne": {
        "perplexity": [5, 10, 20, 30, 50, 75, 100],
        "early_exaggeration": [4.0, 8.0, 12.0, 24.0],
    },
    # local + global structure in one method (Wang et al., JMLR 2021) — the
    # candidate the `global` intent lacked between PCA and t-SNE/UMAP
    "pacmap": {
        "n_neighbors": [4, 6, 8, 10, 15, 20, 30],
        "MN_ratio": [0.1, 0.25, 0.5, 1.0, 2.0],
    },
}

DR_METHODS = list(SEARCH_SPACES)


def neighbor_configs(method: str) -> Iterator[dict[str, Any]]:
    """Enumerate every parameter configuration on the grid for `method`."""
    space = SEARCH_SPACES[method]
    if not space:
        yield {}
        return
    keys = list(space)
    for values in itertools.product(*(space[k] for k in keys)):
        yield dict(zip(keys, values))


def _clip_params(method: str, params: dict[str, Any], n: int) -> dict[str, Any]:
    """Keep neighborhood-size parameters valid for small datasets."""
    p = dict(params)
    if method in ("umap", "pacmap") and "n_neighbors" in p:
        p["n_neighbors"] = int(min(p["n_neighbors"], max(2, n - 1)))
    if method == "tsne" and "perplexity" in p:
        p["perplexity"] = float(min(p["perplexity"], max(2.0, (n - 1) / 3)))
    return p


def run_dr(
    X: np.ndarray,
    method: str,
    params: dict[str, Any] | None = None,
    random_state: int = 42,
) -> np.ndarray:
    """Run a DR method with a unified interface. Returns (n, 2) float32."""
    params = _clip_params(method, params or {}, X.shape[0])

    if method == "pca":
        from sklearn.decomposition import PCA

        Y = PCA(n_components=2, random_state=random_state).fit_transform(X)

    elif method == "tsne":
        from sklearn.manifold import TSNE

        Y = TSNE(
            n_components=2,
            random_state=random_state,
            init="pca",
            **params,
        ).fit_transform(X)

    elif method == "umap":
        try:
            from umap import UMAP
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install umap-learn") from e

        Y = UMAP(n_components=2, random_state=random_state, **params).fit_transform(X)

    elif method == "pacmap":
        try:
            from pacmap import PaCMAP
        except ImportError as e:  # pragma: no cover
            raise ImportError("pip install pacmap") from e

        Y = PaCMAP(n_components=2, random_state=random_state, **params).fit_transform(X)

    else:
        raise KeyError(f"unknown method {method!r}; available: {DR_METHODS}")

    return np.asarray(Y, dtype=np.float32)
