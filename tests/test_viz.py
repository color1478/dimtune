"""Smoke tests for the visualization layer (PCA only — no UMAP/t-SNE cost)."""
import json

import numpy as np
import pytest

from dimtune.cache import EmbeddingCache
from dimtune.data import load_builtin
from dimtune.dr import run_dr
from dimtune.intent import normalize_weights
from dimtune.metrics import weighted_reward
from dimtune.metrics.quality import METRIC_NAMES
from dimtune.viz import (
    build_payload,
    build_report,
    curves_from_transfer,
    describe_dataset,
    explain_clusters,
    find_clusters,
    neighborhood_preservation,
    select_candidates,
)
from dimtune.viz.explain import MAX_CLUSTERS
from dimtune.viz.palette import CATEGORICAL, MAX_SERIES, series_color


@pytest.fixture(scope="module")
def ds():
    return load_builtin("wine")


@pytest.fixture(scope="module")
def emb(ds):
    return run_dr(ds.X, "pca")


def test_feature_names_travel_with_the_dataset(ds):
    names = ds.meta.get("feature_names")
    assert names and len(names) == ds.d
    assert "alcohol" in names


@pytest.mark.parametrize("name", ["iris", "wine", "digits", "breast_cancer"])
def test_every_builtin_loads_with_feature_names(name):
    """sklearn returns feature_names as a list for some and an ndarray for
    others; the loader must survive both."""
    d = load_builtin(name)
    names = d.meta["feature_names"]
    assert len(names) == d.d
    assert all(isinstance(n, str) for n in names)


def test_find_clusters_orders_by_size(ds, emb):
    labels, k = find_clusters(emb, ds.y)
    assert k == len(np.unique(ds.y))
    sizes = np.bincount(labels, minlength=k)
    assert list(sizes) == sorted(sizes, reverse=True)


def test_find_clusters_never_exceeds_the_palette(ds, emb):
    _, k = find_clusters(emb, ds.y, k=99)
    assert k <= MAX_CLUSTERS


def test_neighborhood_preservation_is_a_fraction(ds, emb):
    rel = neighborhood_preservation(ds.X, emb, k=10)
    assert rel.shape == (ds.n,)
    assert rel.min() >= 0.0 and rel.max() <= 1.0
    # PCA on wine keeps a good share of the local neighbourhoods
    assert rel.mean() > 0.2


def test_core_score_is_high_at_the_centre(ds, emb):
    """A point sitting on its cluster's centroid must score above one that sits
    between two clusters — otherwise the size/opacity encoding is meaningless."""
    from dimtune.viz import core_score

    labels, k = find_clusters(emb, ds.y)
    core = core_score(ds.X, labels)
    assert core.shape == (ds.n,)
    assert core.min() >= 0.0 and core.max() <= 1.0

    centroids = np.stack([ds.X[labels == c].mean(axis=0) for c in range(k)])
    at_centre = np.linalg.norm(ds.X - centroids[labels], axis=1)
    # the 10 points closest to their own centroid should out-score the 10 furthest
    order = np.argsort(at_centre)
    assert core[order[:10]].mean() > core[order[-10:]].mean()


def test_core_score_degenerates_safely(ds, emb):
    from dimtune.viz import core_score

    one = np.zeros(ds.n, dtype=int)
    assert np.all(core_score(ds.X, one) == 1.0)   # a single cluster has no rival


def test_explain_clusters_payload(ds, emb):
    ex = explain_clusters(ds.X, emb, ds.y, feature_names=ds.meta["feature_names"], top_features=4)
    assert ex["quality"]["k"] >= 2
    assert -1.0 <= ex["quality"]["ari"] <= 1.0
    total = sum(c["size"] for c in ex["clusters"])
    assert total == ds.n
    assert 0.0 <= ex["quality"]["mean_core"] <= 1.0
    lo, hi = ex["quality"]["core_range"]
    assert 0.0 <= lo <= hi <= 1.0
    for c in ex["clusters"]:
        assert 0.0 <= c["core"] <= 1.0
        assert 0.0 <= c["periphery_share"] <= 1.0
        assert len(c["top_features"]) == 4
        assert c["top_features"][0]["name"] in ds.meta["feature_names"]
        # sorted by |effect|, descending
        effects = [abs(f["effect"]) for f in c["top_features"]]
        assert effects == sorted(effects, reverse=True)
        assert 0.0 <= c["purity"] <= 1.0


def test_explain_clusters_without_labels(ds, emb):
    ex = explain_clusters(ds.X, emb, None)
    assert "ari" not in ex["quality"]
    assert all("purity" not in c for c in ex["clusters"])


def test_describe_dataset(ds):
    info = describe_dataset(ds.X, ds.y, ds.name, ds.meta)
    assert info["n"] == ds.n and info["d"] == ds.d
    assert info["n_classes"] == 3
    assert 1 <= info["intrinsic_dim_95"] <= ds.d


def test_select_candidates_starts_from_the_default_config():
    from dimtune.rl.env import default_params

    picked = select_candidates(["umap"], per_method=3)
    assert len(picked) == 3
    assert picked[0] == ("umap", default_params("umap"))
    assert len({tuple(sorted(p.items())) for _, p in picked}) == 3  # no duplicates


def test_palette_never_cycles():
    assert series_color(0) == CATEGORICAL[0]
    assert series_color(MAX_SERIES) != CATEGORICAL[0]  # folds to Other, does not wrap


def test_build_payload_and_report(ds, tmp_path):
    cache = EmbeddingCache(tmp_path)
    weights = normalize_weights({})
    payload = build_payload(
        ds, weights, cache,
        intent_text="I want to see the structure",
        candidates=[("pca", {})],
        max_points=100,
        thumb_points=50,
    )
    assert payload["best"]["method"] == "pca"
    assert len(payload["scatter"]["x"]) == 100
    assert len(payload["candidates"][0]["thumb"]["x"]) == 50
    # embeddings must not leak into the payload — they'd blow up the file
    assert "embedding" not in payload["candidates"][0]

    html = build_report(payload)
    assert html.startswith("<!doctype html>")
    # the payload round-trips through the embedded JSON block, and no value in it
    # can close that block early
    blob = html.split('type="application/json">')[1].split("</script>")[0]
    assert json.loads(blob.replace("<\\/", "</"))["best"]["method"] == "pca"


def test_label_slots_fold_past_eight(tmp_path):
    """A dataset with more classes than palette slots must not generate a 9th hue."""
    from dimtune.data import Dataset

    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 5)).astype(np.float32)
    y = rng.integers(0, 12, size=300)
    fake = Dataset(name="synthetic-12class", X=X, y=y)
    cache = EmbeddingCache(tmp_path)

    payload = build_payload(fake, normalize_weights({}), cache,
                            candidates=[("pca", {})], max_points=100, thumb_points=50)
    assert len(payload["label_slots"]) == MAX_SERIES - 1
    assert payload["label_other"] == 12 - (MAX_SERIES - 1)


def test_reward_parity_with_javascript():
    """The studio re-scores candidates in the browser; the two must not drift."""
    import shutil
    import subprocess
    from pathlib import Path

    if shutil.which("node") is None:
        pytest.skip("node not available")

    rng = np.random.default_rng(0)
    cases = []
    for i in range(40):
        m = {k: float(rng.random()) for k in METRIC_NAMES}
        if i % 3 == 0:
            m["knn_accuracy"] = None          # unlabeled: weight gets redistributed
        w = dict(zip(METRIC_NAMES, rng.dirichlet(np.ones(len(METRIC_NAMES))).tolist()))
        if i % 7 == 0:
            w = {k: 0.0 for k in METRIC_NAMES}  # degenerate: falls back to uniform
        cases.append({"metrics": m, "weights": w})

    script = Path(__file__).with_name("test_reward_parity.js")
    out = subprocess.run(["node", str(script)], input=json.dumps(cases),
                         capture_output=True, text=True, check=True)
    js = json.loads(out.stdout)
    for case, js_value in zip(cases, js):
        assert weighted_reward(case["metrics"], case["weights"]) == pytest.approx(js_value)


def test_zoom_math():
    """Box-select zoom geometry: round trips, padding, and the flipped y axis."""
    import shutil
    import subprocess
    from pathlib import Path

    if shutil.which("node") is None:
        pytest.skip("node not available")

    script = Path(__file__).with_name("test_zoom_math.js")
    out = subprocess.run(["node", str(script)], capture_output=True, text=True, check=True)
    result = json.loads(out.stdout)
    assert result["ok"], "\n".join(result["failures"])


def test_curves_from_transfer():
    results = {
        "holdout": "wine", "budget": 3,
        "runs": [
            {"seed": 0, "rl": {"curve": [0.1, 0.5, 0.9]}, "bo": {"curve": [0.2, 0.3, 0.4]},
             "random": {"curve": [0.1, 0.1, 0.2]}},
            {"seed": 1, "rl": {"curve": [0.3, 0.5, 0.9]}, "bo": {"curve": [0.2, 0.3, 0.6]},
             "random": {"curve": [0.1, 0.3, 0.2]}},
        ],
    }
    curves = curves_from_transfer(results)
    assert [s["name"] for s in curves["series"]] == ["rl", "bo", "random"]
    assert curves["series"][0]["values"] == [0.2, 0.5, 0.9]  # averaged over seeds


def test_curves_from_transfer_tolerates_old_files():
    """Runs recorded before curves were logged must degrade, not crash."""
    assert curves_from_transfer({"runs": [{"seed": 0, "rl": {"best_reward": 0.9}}]}) is None
    assert curves_from_transfer({}) is None
