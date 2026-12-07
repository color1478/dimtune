"""Studio endpoint tests — the JSON contract assets/studio.js is written against."""
import json
import io

import numpy as np
import pandas as pd
import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

import api.main as apimod  # noqa: E402


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    # keep the test run out of the project's real cache_store/
    apimod.CACHE = apimod.EmbeddingCache(tmp_path_factory.mktemp("cache"))
    return TestClient(apimod.app)


@pytest.fixture(scope="module")
def session(client):
    r = client.post("/api/session", data={"dataset": "wine"})
    assert r.status_code == 200
    return r.json()


def test_studio_page_and_assets(client):
    assert "DimTune studio" in client.get("/").text
    assert client.get("/tokens.css").text.startswith(":root")
    for name in ("viz.js", "viz.css", "studio.js", "studio.css"):
        assert client.get(f"/assets/{name}").status_code == 200


def test_catalog_shape(client):
    cat = client.get("/api/catalog").json()
    assert "wine" in cat["builtin"]
    assert {"pca", "umap", "tsne"} == set(cat["search_space"])
    assert cat["tokens"]["metric_labels"]["knn_accuracy"]
    # every method has a default that is a point on its own grid
    for m, params in cat["defaults"].items():
        for k, v in params.items():
            assert v in cat["search_space"][m][k]


def test_session_describes_the_dataset(session):
    assert session["dataset"]["n"] == 178 and session["dataset"]["d"] == 13
    assert session["label_slots"] and session["label_other"] == 0


def test_session_rejects_empty_request(client):
    assert client.post("/api/session", data={}).status_code == 400


def test_expired_session_is_reported(client):
    r = client.post("/api/evaluate",
                    json={"session_id": "gone", "method": "pca", "params": {}, "weights": {}})
    assert r.status_code == 404


def test_evaluate_and_explain(client, session):
    sid = session["session_id"]
    ev = client.post("/api/evaluate", json={
        "session_id": sid, "method": "pca", "params": {}, "weights": {},
    }).json()
    assert 0 <= ev["reward"] <= 1
    assert set(ev["metrics"]) == {"trustworthiness", "continuity",
                                  "knn_accuracy", "distance_correlation"}
    # thumbnails are keyed on the labels, fixed for the whole session
    assert ev["thumb"]["color_by"] == "label"
    assert len(ev["thumb"]["x"]) == len(ev["thumb"]["cluster"])

    ex = client.post("/api/explain", json={
        "session_id": sid, "method": "pca", "params": {},
    }).json()
    assert ex["showing"] == {"method": "pca", "params": {}}
    assert len(ex["scatter"]["x"]) == len(ex["scatter"]["cluster"])
    assert "assignment" not in ex          # numpy array must never hit the wire
    assert sum(c["size"] for c in ex["clusters"]) == 178
    # the core/edge view needs a per-point core score in the scatter payload
    assert len(ex["scatter"]["core"]) == len(ex["scatter"]["x"])
    assert all(0.0 <= v <= 1.0 for v in ex["scatter"]["core"])
    assert "mean_core" in ex["clusters_quality"]


def test_params_are_snapped_onto_the_grid(client, session):
    """A <select> sends 0, the grid holds 0.0 — different cache keys otherwise."""
    sid = session["session_id"]
    call = lambda p: client.post("/api/evaluate", json={   # noqa: E731
        "session_id": sid, "method": "umap", "params": p, "weights": {}}).json()["params"]
    assert call({"n_neighbors": 5, "min_dist": 0}) == {"n_neighbors": 5, "min_dist": 0.0}
    assert call({"n_neighbors": 7, "min_dist": 0.09}) == {"n_neighbors": 5, "min_dist": 0.1}
    assert call({"n_neighbors": 10 ** 6, "min_dist": 99}) == {"n_neighbors": 100, "min_dist": 0.8}
    assert call({}) == apimod.default_params("umap")              # missing keys -> grid defaults
    # a parameter-free method drops whatever it is handed
    assert client.post("/api/evaluate", json={
        "session_id": sid, "method": "pca", "params": {"bogus": 1}, "weights": {},
    }).json()["params"] == {}


def test_unknown_method_rejected(client, session):
    r = client.post("/api/evaluate", json={
        "session_id": session["session_id"], "method": "definitely-not-a-method",
        "params": {}, "weights": {},
    })
    assert r.status_code == 400


def test_candidates_are_capped(client):
    """per_method is clamped to 30 — enough for the full UMAP grid, not unbounded."""
    cfgs = client.post("/api/candidates", json={"methods": ["umap"], "per_method": 999}).json()
    assert len(cfgs["configs"]) <= 30
    assert all(c["method"] == "umap" for c in cfgs["configs"])


def test_candidates_never_exceed_the_grid(client):
    """A method with a small grid (pca has one config) must not be padded."""
    cfgs = client.post("/api/candidates", json={"methods": ["pca"], "per_method": 999}).json()
    assert len(cfgs["configs"]) == 1


def test_csv_upload_keeps_column_names(client):
    rng = np.random.default_rng(0)
    df = pd.DataFrame(rng.normal(size=(60, 4)), columns=["alpha", "beta", "gamma", "delta"])
    df["grp"] = rng.integers(0, 3, size=60)
    buf = io.StringIO()
    df.to_csv(buf, index=False)

    r = client.post("/api/session",
                    files={"file": ("mine.csv", buf.getvalue(), "text/csv")},
                    data={"label_column": "grp"})
    assert r.status_code == 200
    sid = r.json()["session_id"]
    assert r.json()["dataset"]["d"] == 4          # the label column was popped

    ex = client.post("/api/explain", json={
        "session_id": sid, "method": "pca", "params": {}}).json()
    names = {f["name"] for c in ex["clusters"] for f in c["top_features"]}
    assert names <= {"alpha", "beta", "gamma", "delta"}


def test_csv_needs_two_numeric_columns(client):
    r = client.post("/api/session",
                    files={"file": ("thin.csv", "a,b\n1,x\n2,y\n", "text/csv")},
                    data={"label_column": ""})
    assert r.status_code == 400


def test_recommend_without_a_policy(client, session):
    """No checkpoint is a 400 the studio can fall back from, not a 500."""
    if apimod.POLICY_PATH.exists():
        pytest.skip("a trained policy is present")
    r = client.post("/api/recommend", json={"session_id": session["session_id"]})
    assert r.status_code == 400


def test_policy_endpoint(client, session):
    """The RL-prediction contract the browser panel is written against."""
    sid = session["session_id"]
    body = {"session_id": sid, "weights": {}, "steps": 3,
            "configs": [{"method": "pca", "params": {}},
                        {"method": "umap", "params": {"n_neighbors": 5, "min_dist": 0}}]}
    r = client.post("/api/policy", json=body)
    if not apimod.POLICY_PATH.exists():
        assert r.status_code == 400          # no checkpoint -> fall back, not a 500
        return
    out = r.json()
    assert set(out) == {"predicted", "trajectory", "converged", "scores"}
    assert out["trajectory"][0]["method"] == "pca"        # episodes start from PCA
    assert out["predicted"]["method"] in {"pca", "umap", "tsne"}
    # The walk never revisits a config: action_mask() forbids STAY while any
    # move exists, so a policy standing on its preferred config is forced to
    # move and would otherwise ping-pong between two neighbours for the whole
    # budget. The rollout stops at the first revisit and says so.
    visited = [(t["method"], json.dumps(t["params"], sort_keys=True))
               for t in out["trajectory"]]
    assert len(visited) == len(set(visited))
    assert len(out["scores"]) == 2
    for s in out["scores"]:
        assert isinstance(s["q"], float)
    # scored params come back snapped onto the grid
    umap_score = next(s for s in out["scores"] if s["method"] == "umap")
    assert umap_score["params"]["min_dist"] == 0.0


def test_interpret_uses_only_given_facts(client):
    facts = {"intent": "make the clusters stand out",
             "top_metric": {"phrase": "whether same labels group", "weight": 0.5},
             "config": {"method": "umap", "params_text": "n_neighbors=15", "n_candidates": 6, "rank": 1,
                        "by_policy": False},
             "quality": {"k": 2, "low_reliability_share": 0.4},
             "clusters": [{"id": 0, "share": 0.6, "purity": None, "reliability": 0.7,
                           "top_features": [{"name": "x1", "effect": 1.2}]},
                          {"id": 1, "share": 0.4, "purity": 0.9, "dominant_label": "b", "reliability": 0.5,
                           "top_features": [{"name": "x2", "effect": -0.8}]}]}
    r = client.post("/api/interpret", json={"facts": facts}).json()
    assert r["source"] == "template"
    text = " ".join(r["lines"])
    assert "UMAP" in text and "x1 high" in text and "x2 low" in text
    assert "caution" in text and "C1 (50%)" in text   # 40% lost > 25% -> caution; least reliable = C1
    assert "make the clusters stand out" in r["prompt"]
