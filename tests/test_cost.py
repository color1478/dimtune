import numpy as np
import pytest

pytest.importorskip("torch")

from dimtune.rl import cost as C  # noqa: E402
from dimtune.rl.env import all_configs  # noqa: E402
from dimtune.rl.portfolio import Prior  # noqa: E402

from test_portfolio import FakeGrid  # noqa: E402

N = len(all_configs())


def test_untrained_residual_equals_heuristic_and_stops_when_costly():
    rng = np.random.default_rng(0)
    prior = Prior([FakeGrid(rng.random(N)) for _ in range(3)], {})
    cost, rewards = np.ones(N), rng.random(N)
    model = C.CostScorer(residual=True).eval()
    first = C.search(model, prior, cost, 0.001, {}, rewards)
    assert first[0] == int(np.argmax(C.heuristic(prior, cost, 0.001, [])))
    assert len(set(first)) == len(first)
    assert len(C.search(model, prior, cost, 10.0, {}, rewards)) == 1


def test_umap_compile_time_is_removed():
    sec = np.ones(N)
    i = next(i for i, (m, _) in enumerate(all_configs()) if m == "umap")
    sec[i] = 50.0
    assert C.relative_costs(sec)[i] == 1.0
