"""Smoke tests for the core pipeline (fast: iris/wine + PCA only where possible)."""
import numpy as np
import pytest

from dimtune.cache import EmbeddingCache
from dimtune.data import load_builtin
from dimtune.dr import run_dr, neighbor_configs, SEARCH_SPACES
from dimtune.intent import RuleBasedExtractor, normalize_weights
from dimtune.metrics import compute_metrics, weighted_reward
from dimtune.metrics.quality import METRIC_NAMES
from dimtune.rl.env import ACTIONS, GridTuningEnv, default_params
from dimtune.rl.state import STATE_DIM, build_state, meta_features


@pytest.fixture(scope="module")
def ds():
    return load_builtin("wine")


def test_dataset_shapes(ds):
    assert ds.X.ndim == 2 and ds.X.dtype == np.float32
    assert ds.y is not None and len(ds.y) == ds.n


def test_pca_and_metrics(ds):
    Y = run_dr(ds.X, "pca")
    assert Y.shape == (ds.n, 2)
    m = compute_metrics(ds.X, Y, ds.y)
    for name in METRIC_NAMES:
        assert name in m
        if m[name] is not None:
            assert 0.0 <= m[name] <= 1.0


def test_weighted_reward_renormalizes():
    m = {"trustworthiness": 0.8, "continuity": 0.6, "knn_accuracy": None,
         "distance_correlation": 0.4}
    r = weighted_reward(m, {"trustworthiness": 1.0})
    assert r == pytest.approx(0.8)
    r_uniform = weighted_reward(m, {})
    assert r_uniform == pytest.approx((0.8 + 0.6 + 0.4) / 3)


def test_search_space_enumeration():
    assert list(neighbor_configs("pca")) == [{}]
    umap_cfgs = list(neighbor_configs("umap"))
    assert len(umap_cfgs) == len(SEARCH_SPACES["umap"]["n_neighbors"]) * len(
        SEARCH_SPACES["umap"]["min_dist"]
    )


def test_cache_roundtrip(ds, tmp_path):
    cache = EmbeddingCache(tmp_path)
    rec1 = cache.get_or_compute(ds, "pca", {})
    assert rec1["elapsed_sec"] > 0
    rec2 = cache.get(ds.name, "pca", {})
    assert rec2 is not None
    np.testing.assert_allclose(rec1["embedding"], rec2["embedding"])


def test_state_and_env(ds, tmp_path):
    phi = meta_features(ds.X, ds.y)
    w = normalize_weights({})
    s = build_state(phi, w, "pca", default_params("pca"), 0.5, 0.0)
    assert s.shape == (STATE_DIM,)

    cache = EmbeddingCache(tmp_path)
    env = GridTuningEnv(ds, w, cache, horizon=3, start_method="pca")
    s = env.reset()
    assert s.shape == (STATE_DIM,)
    total = 0.0
    done = False
    # stay-only episode: no DR beyond initial PCA is computed -> fast
    while not done:
        s, r, done, info = env.step(ACTIONS - 1)
        total += r
    assert info["best_R"] > 0


def test_intent_rule_based():
    w = RuleBasedExtractor().extract("make the clusters clearly separated")
    assert abs(sum(w.values()) - 1.0) < 1e-9
    assert w["knn_accuracy"] == max(w.values())


def test_openml_catalog_structure():
    """Catalog sanity (no network): 15+ datasets, valid ids, domain coverage."""
    from dimtune.data import OPENML_CATALOG

    assert len(OPENML_CATALOG) >= 15
    for name, entry in OPENML_CATALOG.items():
        assert isinstance(entry["data_id"], int) and entry["data_id"] > 0
        assert entry["domain"]
    domains = {e["domain"] for e in OPENML_CATALOG.values()}
    assert {"medical", "sensor", "image"} <= domains


def test_lodo_curve_stats():
    """Sample-efficiency reduction used by scripts/evaluate_lodo.py."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "evaluate_lodo", Path(__file__).parent.parent / "scripts" / "evaluate_lodo.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    # grid range [0.5, 1.0]; curve reaches 95% of the range (0.975) at step 3
    stats = mod.curve_stats([0.5, 0.9, 0.98, 0.98], lo=0.5, hi=1.0, budget=6)
    assert stats["steps_to_95"] == 3
    assert stats["steps_to_99"] is None          # 0.995 never reached
    assert abs(stats["final_norm"] - 0.96) < 1e-9
    # padding: short curve extends with its last value up to the budget
    assert abs(stats["auc_norm"] - (0.0 + 0.8 + 0.96 * 4) / 6) < 1e-9
    # values above hi are clipped, not >1
    assert mod.curve_stats([2.0], lo=0.5, hi=1.0, budget=2)["final_norm"] == 1.0


def test_budget_sweep_norm_at_k():
    """norm_at_k reads the cumulative best-so-far curve at k evaluations."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location(
        "analyze_budget", Path(__file__).parent.parent / "scripts" / "analyze_budget.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    curve = [0.5, 0.75, 1.0]            # grid range [0.5, 1.0] -> 0.0, 0.5, 1.0
    assert mod.norm_at_k(curve, 0.5, 1.0, 1) == 0.0
    assert mod.norm_at_k(curve, 0.5, 1.0, 2) == 0.5
    assert mod.norm_at_k(curve, 0.5, 1.0, 3) == 1.0
    # k beyond the curve clamps to its last value (searcher ended early)
    assert mod.norm_at_k(curve, 0.5, 1.0, 99) == 1.0
