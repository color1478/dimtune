"""dimtune.eval: grid-normalized quality, cross-loss, distinct optima."""
import hashlib
import json

import numpy as np

from dimtune.data import load_builtin
from dimtune.eval import GridView, cross_loss, distinct_optima
from dimtune.metrics import weighted_reward
from dimtune.metrics.quality import METRIC_NAMES
from dimtune.rl.env import all_configs

INTENTS = {
    "a": {"trustworthiness": 1.0},
    "b": {"distance_correlation": 1.0},
    "u": {m: 0.25 for m in METRIC_NAMES},
}


class FakeCache:
    def metrics_or_compute(self, ds, method, params):
        h = hashlib.sha256(json.dumps([ds.name, method, params], sort_keys=True).encode())
        rng = np.random.default_rng(int(h.hexdigest()[:8], 16))
        return dict(zip(METRIC_NAMES, (0.6 + 0.4 * rng.random(len(METRIC_NAMES))).tolist()))


def _grid():
    ds = load_builtin("iris")
    return ds, GridView(ds, FakeCache())


def test_rewards_match_scalar_weighted_reward():
    ds, g = _grid()
    w = {"trustworthiness": 0.3, "knn_accuracy": 0.7}
    cache = FakeCache()
    for i in (0, 5, len(g.configs) - 1):
        m, p = g.configs[i]
        assert np.isclose(g.rewards(w)[i], weighted_reward(cache.metrics_or_compute(ds, m, p), w))


def test_quality_is_grid_normalized():
    _, g = _grid()
    q = g.quality(INTENTS["u"])
    assert len(q) == len(all_configs())
    assert np.isclose(q.min(), 0.0) and np.isclose(q.max(), 1.0)
    assert q[g.argmax(INTENTS["u"])] == 1.0


def test_argmax_among_subset_and_defaults():
    _, g = _grid()
    among = [3, 10, 40]
    r = g.rewards(INTENTS["a"])
    assert g.argmax(INTENTS["a"], among=among) == among[int(np.argmax(r[among]))]
    assert len(g.defaults()) == 4 and g.configs[g.defaults()[0]][0] == "pca"


def test_cross_loss_diagonal_zero_and_bounded():
    _, g = _grid()
    cl = cross_loss(g, INTENTS)
    for t in INTENTS:
        assert cl[t][t] == 0.0
        assert all(0.0 <= v <= 1.0 for v in cl[t].values())
    assert 1 <= distinct_optima(g, INTENTS) <= len(INTENTS)
