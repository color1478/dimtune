"""RL v2 tests (docs/DESIGN.md §9-10): grid, state, env reward/mask/start,
checkpoints, rollouts. A synthetic metric cache stands in for real DR runs,
so the whole 112-config grid is available instantly."""
import hashlib
import json

import numpy as np
import pytest

from dimtune.data import load_builtin
from dimtune.dr.methods import DR_METHODS, SEARCH_SPACES, neighbor_configs
from dimtune.metrics import weighted_reward
from dimtune.metrics.quality import METRIC_NAMES
from dimtune.rl.env import (
    ACTIONS, STAY, GridTuningEnv, all_configs, collect_offline_transitions, default_params,
)
from dimtune.rl.state import (
    N_META, STATE_DIM, build_state, meta_features, meta_features_raw, state_dim,
)

torch = pytest.importorskip("torch")
from dimtune.rl.agent import DiscreteCQLAgent  # noqa: E402
from dimtune.rl.rollout import hybrid_search, rl_rollout  # noqa: E402


class FakeCache:
    """Deterministic pseudo-metrics per (dataset, config); counts evaluations."""

    def __init__(self):
        self.calls = 0

    def metrics_or_compute(self, ds, method, params):
        self.calls += 1
        h = hashlib.sha256(json.dumps([ds.name, method, params], sort_keys=True).encode())
        rng = np.random.default_rng(int(h.hexdigest()[:8], 16))
        return dict(zip(METRIC_NAMES, (0.6 + 0.4 * rng.random(len(METRIC_NAMES))).tolist()))

    def get_or_compute(self, ds, method, params):
        return {"metrics": self.metrics_or_compute(ds, method, params)}


@pytest.fixture(scope="module")
def ds():
    return load_builtin("wine")


W = {"trustworthiness": 0.1, "continuity": 0.2, "knn_accuracy": 0.3, "distance_correlation": 0.4}


# --------------------------------------------------------------------- grid
def test_grid_v2_extends_v1_without_moving_defaults():
    configs = all_configs()
    assert len(configs) == 112
    assert "pacmap" in DR_METHODS
    v1 = {"umap": {"n_neighbors": [5, 10, 15, 30, 50, 100], "min_dist": [0.0, 0.1, 0.25, 0.5, 0.8]},
          "tsne": {"perplexity": [5, 10, 30, 50, 100], "early_exaggeration": [4.0, 12.0, 24.0]}}
    for m, axes in v1.items():       # every v1 value survives -> v1 cache entries reused
        for ax, vals in axes.items():
            assert set(vals) <= set(SEARCH_SPACES[m][ax])
    # start config / G2 manual baseline unchanged from v1
    assert default_params("umap") == {"n_neighbors": 30, "min_dist": 0.25}
    assert default_params("tsne") == {"perplexity": 30, "early_exaggeration": 12.0}
    assert default_params("pacmap") == {"n_neighbors": 10, "MN_ratio": 0.5}   # library default
    assert all(len(s) <= 2 for s in SEARCH_SPACES.values())   # 2 movable axes per method


def test_pacmap_runs():
    pytest.importorskip("pacmap")
    from dimtune.dr import run_dr

    Y = run_dr(np.random.default_rng(0).random((120, 8)).astype(np.float32), "pacmap",
               default_params("pacmap"))
    assert Y.shape == (120, 2) and np.isfinite(Y).all()


# -------------------------------------------------------------------- state
def test_meta_features_are_scaled(ds):
    raw, phi = meta_features_raw(ds.X, ds.y), meta_features(ds.X, ds.y)
    assert phi.shape == raw.shape == (N_META,)
    assert np.all(np.abs(phi) <= 5.0)
    assert np.abs(phi).max() < np.abs(raw).max() or np.abs(raw).max() <= 5.0


def test_state_interaction_block(ds):
    phi = meta_features(ds.X, ds.y)
    s = build_state(phi, W, "umap", default_params("umap"), 0.8, 0.5, best_reward=0.9)
    assert s.shape == (STATE_DIM,) == (state_dim(True),)
    w = np.array([W[m] for m in METRIC_NAMES], dtype=np.float32)
    k = len(METRIC_NAMES)
    np.testing.assert_allclose(s[N_META + k: N_META + k + k * N_META], np.outer(w, phi).ravel(),
                               rtol=1e-6)
    np.testing.assert_allclose(s[-3:], [0.8, 0.9, 0.5])          # R, best R, t/T
    s0 = build_state(phi, W, "umap", default_params("umap"), 0.8, 0.5, interaction=False)
    assert s0.shape == (state_dim(False),) and state_dim(False) == STATE_DIM - k * N_META


# ---------------------------------------------------------------------- env
def test_mask_keeps_stay_and_blocks_noops(ds):
    env = GridTuningEnv(ds, W, FakeCache(), start="pca")
    mask = env.action_mask()
    assert mask[STAY]                                    # v1 masked this -> ping-pong
    assert not mask[DR_METHODS.index("pca")]             # already on default PCA
    assert not mask[len(DR_METHODS):STAY].any()          # PCA has no parameter axes
    env.reset(("umap", {"n_neighbors": 5, "min_dist": 0.8}))
    mask = env.action_mask()
    i0 = len(DR_METHODS)
    assert not mask[i0] and mask[i0 + 1]                 # n_neighbors at lower end
    assert mask[i0 + 2] and not mask[i0 + 3]             # min_dist at upper end


def test_commit_ends_episode(ds):
    env = GridTuningEnv(ds, W, FakeCache(), horizon=10)
    env.step(DR_METHODS.index("tsne"))
    _, r, done, info = env.step(STAY)
    assert done and info["committed"] and r == 0.0 and env.t == 1
    with pytest.raises(AssertionError):
        env.step(STAY)


@pytest.mark.parametrize("norm", ["grid", "metric"])
def test_reward_telescopes_to_best_so_far(ds, norm):
    """Sum of rewards = S(best_T) - S(start) - c * moves: exactly the
    best-so-far objective, no stray 'where you end' term (v1 bug)."""
    c = 0.01
    env = GridTuningEnv(ds, W, FakeCache(), horizon=12, start="random", reward_norm=norm,
                        step_cost=c, seed=3)
    s_start = env.best_S
    rng = np.random.default_rng(0)
    total, moves, done = 0.0, 0, False
    while not done:
        a = int(rng.choice(np.flatnonzero(env.action_mask()[:STAY])))
        _, r, done, _ = env.step(a)
        total += r
        moves += 1
    assert total == pytest.approx(env.best_S - s_start - c * moves, abs=1e-9)
    # S is normalized over the grid: its range is exactly [0, 1]
    scores = [env.score(env._metrics(m, p)) for m, p in all_configs()]
    assert min(scores) == pytest.approx(0.0, abs=1e-9)
    assert max(scores) == pytest.approx(1.0, abs=1e-9)


def test_raw_R_is_still_reported(ds):
    """Normalization changes the training signal only — R/best_R stay the
    user-facing weighted quality."""
    cache = FakeCache()
    env = GridTuningEnv(ds, W, cache, reward_norm="grid", start="pca")
    assert env.R == pytest.approx(weighted_reward(cache.metrics_or_compute(ds, "pca", {}), W))


def test_metric_norm_changes_the_objective(ds):
    g = GridTuningEnv(ds, W, FakeCache(), reward_norm="grid")
    m = GridTuningEnv(ds, W, FakeCache(), reward_norm="metric")
    sg = [g.score(g._metrics(*c)) for c in all_configs()]
    sm = [m.score(m._metrics(*c)) for c in all_configs()]
    assert not np.allclose(sg, sm)


def test_random_start_is_seeded_and_covers_methods(ds):
    def start(seed):
        env = GridTuningEnv(ds, W, FakeCache(), start="random", seed=seed)
        return env.method, env.params

    assert start(5) == start(5)
    methods = {GridTuningEnv(ds, W, FakeCache(), start="random", seed=s).method
               for s in range(40)}
    assert len(methods) >= 3


def test_inference_env_never_builds_the_grid(ds):
    """reward_norm='none' (API/eval rollouts) must not evaluate all 112 configs
    — on a user upload every one of them would be a real DR run."""
    cache = FakeCache()
    GridTuningEnv(ds, W, cache)
    assert cache.calls == 1


def test_collect_transitions(ds):
    tr = collect_offline_transitions([ds], FakeCache(), n_episodes_per_dataset=20,
                                     horizon=8, random_state=0)
    assert all(t[0].shape == (STATE_DIM,) for t in tr)
    acts = [t[1] for t in tr]
    assert STAY in acts and len(set(acts)) > 4
    # rewards: >= -cost, and at most the full normalized range
    rs = np.array([t[2] for t in tr])
    assert rs.min() >= -0.01 - 1e-9 and rs.max() <= 1.0
    # COMMIT transitions are terminal with zero reward
    assert all(t[4] and t[2] == 0.0 for t in tr if t[1] == STAY)


# --------------------------------------------------------- agent / rollout
def test_checkpoint_roundtrip_and_v1_refusal(tmp_path):
    a = DiscreteCQLAgent(STATE_DIM, ACTIONS, seed=1)
    p = tmp_path / "p.pt"
    a.save(str(p), meta={"interaction": True})
    b = DiscreteCQLAgent.from_checkpoint(str(p))
    s = np.random.default_rng(0).random(STATE_DIM).astype(np.float32)
    np.testing.assert_allclose(a.q_values(s), b.q_values(s))
    assert b.meta == {"interaction": True}

    v1 = tmp_path / "v1.pt"
    torch.save(a.q.state_dict(), v1)                      # v1 format: bare state_dict
    with pytest.raises(ValueError, match="v1 checkpoint"):
        DiscreteCQLAgent.from_checkpoint(str(v1))
    with pytest.raises(ValueError, match="state_dim"):
        DiscreteCQLAgent(22, 8).load(str(p))              # v1 shapes vs v2 checkpoint


def test_rl_rollout_and_hybrid(ds):
    agent = DiscreteCQLAgent(STATE_DIM, ACTIONS, seed=0)
    out = rl_rollout(agent, ds, W, FakeCache(), budget=6, start="random", seed=1)
    c = out["curve"]
    assert 1 <= len(c) <= 6 and all(b >= a for a, b in zip(c, c[1:]))
    assert len(out["visited"]) == len(c)

    pytest.importorskip("optuna")
    hyb = hybrid_search(agent, ds, W, FakeCache(), budget=8, rl_steps=3, seed=1)
    h = hyb["curve"]
    assert len(h) == 8 and all(b >= a for a, b in zip(h, h[1:]))
    assert hyb["best_reward"] == pytest.approx(h[-1])
